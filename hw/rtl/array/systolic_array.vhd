--output-stationary int8 systolic array of piped_mac pes (default 8 x 8)
--computes one tile c[rows x cols] = a[rows x k] * b[k x cols] with int32 results
--every valid input beat k carries one column of a (in_a, one value per row) and one row of b
--(in_b, one value per column); in_last marks beat k-1 of the tile
--for a 1x1 convolution: row i = an output pixel, column j = an output channel, k = input channels
--
--dataflow: in_a is skewed so row i starts i clocks late, in_b so column j starts j clocks late;
--activations move right and weights move down one pe per clock, so pe(i,j) sees matching
--a[i][k] and b[k][j]; each pe keeps its own sum c[i][j] and releases it on the tile's last beat
--
--output: one row of c per clock, rows 0..rows-1 in order, out_last on the final row
--out_data holds column j at bits (j+1)*32-1 downto j*32
--
--rules for the driver:
--every tile needs k >= rows valid beats, so two results never meet in one column
--tiles may follow each other with no gap, and in_valid may drop at any time (bubbles)
--there is no back-pressure: the consumer must take a result row every clock out_valid is high
--bias and requantization are applied after the array

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

entity systolic_array is
    generic(
        rows : integer := 8;--pes per column (output pixels per tile)
        cols : integer := 8;--pes per row (output channels per tile)
        data_w : integer := 8--operand width
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;--active-low synchronous reset

        in_valid : in std_logic;--in_a and in_b hold beat k of a tile
        in_last : in std_logic;--last beat of the tile
        in_a : in std_logic_vector(rows*data_w-1 downto 0);--a[i][k] at bits (i+1)*data_w-1 downto i*data_w
        in_b : in std_logic_vector(cols*data_w-1 downto 0);--b[k][j] at bits (j+1)*data_w-1 downto j*data_w

        out_valid : out std_logic;--out_data is row out_row of c
        out_last : out std_logic;--last row of the tile
        out_row : out std_logic_vector(integer(ceil(log2(real(rows))))-1 downto 0);
        out_data : out std_logic_vector(cols*32-1 downto 0)
    );
end systolic_array;

architecture rtl of systolic_array is

    constant acc_w : integer := 32;
    constant row_w : integer := integer(ceil(log2(real(rows))));
    constant a_lane_w : integer := data_w+2;--activation + valid + last
    constant o_lane_w : integer := 1+row_w+acc_w;--valid + row + result

    type data_grid is array (0 to rows, 0 to cols) of std_logic_vector(data_w-1 downto 0);
    type flag_grid is array (0 to rows, 0 to cols) of std_logic;

    signal a_grid : data_grid;--a_grid(i,j) enters pe(i,j) from the left
    signal valid_grid : flag_grid;
    signal last_grid : flag_grid;
    signal b_grid : data_grid;--b_grid(i,j) enters pe(i,j) from above

    signal a_lanes_in : std_logic_vector(rows*a_lane_w-1 downto 0);
    signal a_lanes_skewed : std_logic_vector(rows*a_lane_w-1 downto 0);
    signal b_skewed : std_logic_vector(cols*data_w-1 downto 0);

    signal res_valid : std_logic_vector(rows*cols-1 downto 0);--bit i*cols+j = pe(i,j)
    signal res_data : std_logic_vector(rows*cols*acc_w-1 downto 0);

    signal o_lanes : std_logic_vector(cols*o_lane_w-1 downto 0);--column results before deskew
    signal o_lanes_aligned : std_logic_vector(cols*o_lane_w-1 downto 0);

begin

    assert rows >= 2 report "systolic_array: rows must be at least 2" severity failure;

    gen_a_pack : for i in 0 to rows-1 generate--pack each row's activation with the tile flags
        a_lanes_in((i+1)*a_lane_w-1 downto i*a_lane_w) <=
            in_valid & in_last & in_a((i+1)*data_w-1 downto i*data_w);
    end generate;

    u_skew_a : entity work.skew_buffer
        generic map(lanes => rows, width => a_lane_w, reverse => false)
        port map(clk => clk, rstn => rstn, din => a_lanes_in, dout => a_lanes_skewed);

    u_skew_b : entity work.skew_buffer
        generic map(lanes => cols, width => data_w, reverse => false)
        port map(clk => clk, rstn => rstn, din => in_b, dout => b_skewed);

    gen_left_edge : for i in 0 to rows-1 generate
        a_grid(i, 0) <= a_lanes_skewed(i*a_lane_w+data_w-1 downto i*a_lane_w);
        last_grid(i, 0) <= a_lanes_skewed(i*a_lane_w+data_w);
        valid_grid(i, 0) <= a_lanes_skewed(i*a_lane_w+data_w+1);
    end generate;

    gen_top_edge : for j in 0 to cols-1 generate
        b_grid(0, j) <= b_skewed((j+1)*data_w-1 downto j*data_w);
    end generate;

    gen_row : for i in 0 to rows-1 generate
        gen_col : for j in 0 to cols-1 generate
            u_pe : entity work.systolic_pe
                generic map(data_w => data_w)
                port map(
                    clk => clk,
                    rstn => rstn,
                    a_in => a_grid(i, j),
                    valid_in => valid_grid(i, j),
                    last_in => last_grid(i, j),
                    b_in => b_grid(i, j),
                    a_out => a_grid(i, j+1),
                    valid_out => valid_grid(i, j+1),
                    last_out => last_grid(i, j+1),
                    b_out => b_grid(i+1, j),
                    res_valid => res_valid(i*cols+j),
                    res_data => res_data((i*cols+j+1)*acc_w-1 downto (i*cols+j)*acc_w)
                );
        end generate;
    end generate;

    gen_collect : for j in 0 to cols-1 generate--one collector per column, then pack for the deskew
        signal col_valid_in : std_logic_vector(rows-1 downto 0);
        signal col_data_in : std_logic_vector(rows*acc_w-1 downto 0);
        signal col_valid : std_logic;
        signal col_row : std_logic_vector(row_w-1 downto 0);
        signal col_data : std_logic_vector(acc_w-1 downto 0);
    begin
        gen_gather : for i in 0 to rows-1 generate
            col_valid_in(i) <= res_valid(i*cols+j);
            col_data_in((i+1)*acc_w-1 downto i*acc_w) <= res_data((i*cols+j+1)*acc_w-1 downto (i*cols+j)*acc_w);
        end generate;

        u_collect : entity work.column_collect
            generic map(rows => rows, row_w => row_w, acc_w => acc_w)
            port map(
                clk => clk,
                in_valid => col_valid_in,
                in_data => col_data_in,
                out_valid => col_valid,
                out_row => col_row,
                out_data => col_data
            );

        o_lanes((j+1)*o_lane_w-1 downto j*o_lane_w) <= col_valid & col_row & col_data;
    end generate;

    u_deskew : entity work.skew_buffer--column j is j clocks late, so delay it by cols-1-j
        generic map(lanes => cols, width => o_lane_w, reverse => true)
        port map(clk => clk, rstn => rstn, din => o_lanes, dout => o_lanes_aligned);

    gen_out : for j in 0 to cols-1 generate
        out_data((j+1)*acc_w-1 downto j*acc_w) <= o_lanes_aligned(j*o_lane_w+acc_w-1 downto j*o_lane_w);
    end generate;

    out_valid <= o_lanes_aligned(o_lane_w-1);--every lane is aligned now, so lane 0 speaks for all
    out_row <= o_lanes_aligned(acc_w+row_w-1 downto acc_w);
    out_last <= '1' when o_lanes_aligned(o_lane_w-1) = '1'
                    and unsigned(o_lanes_aligned(acc_w+row_w-1 downto acc_w)) = rows-1 else '0';

end architecture rtl;
