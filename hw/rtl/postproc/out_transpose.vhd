--turns the requantized rows of a tile into pb8 words and writes them to o_buf
--in: 8 rows per tile on in_valid, row i = pixel i, byte j = output channel j (in_last on row 7)
--out: 8 words, word c = channel c of the 8 pixels (byte i = pixel i), at
--o_base + g*o_stride + f*8 + c, where tile n of the job has f = n mod num_f and g = n div num_f
--
--a tile's 8 words are written on the 8 clocks after its last row, while the next tile's rows
--fill the other bank (double buffered); with k >= 8 the next tile can't finish sooner
--tile_done pulses with the tile's last write

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity out_transpose is
    generic(
        addr_w : integer := 14--o_buf word address bits
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;

        start : in std_logic;
        num_f : in std_logic_vector(15 downto 0);
        o_base : in std_logic_vector(addr_w-1 downto 0);
        o_stride : in std_logic_vector(addr_w-1 downto 0);

        in_valid : in std_logic;
        in_last : in std_logic;
        in_data : in std_logic_vector(63 downto 0);--channel j at bits 8*j+7 downto 8*j

        obuf_addr : out std_logic_vector(addr_w-1 downto 0);
        obuf_en : out std_logic;
        obuf_we : out std_logic;
        obuf_din : out std_logic_vector(63 downto 0);
        tile_done : out std_logic
    );
end out_transpose;

architecture rtl of out_transpose is

    type byte_bank is array (0 to 127) of std_logic_vector(7 downto 0);--bank b, channel c, pixel i at b*64+c*8+i
    signal mat : byte_bank := (others => (others => '0'));

    signal fill_bank : integer range 0 to 1 := 0;
    signal row : unsigned(2 downto 0) := (others => '0');

    signal wr_active : std_logic := '0';
    signal wr_bank : integer range 0 to 1 := 0;
    signal wr_c : unsigned(2 downto 0) := (others => '0');
    signal wr_base : unsigned(addr_w-1 downto 0) := (others => '0');--first word of the tile being written

    signal tile_base : unsigned(addr_w-1 downto 0) := (others => '0');--first word of the next tile to write
    signal grp_base : unsigned(addr_w-1 downto 0) := (others => '0');--first word of the current pixel group
    signal f_cnt : unsigned(15 downto 0) := (others => '0');

    signal r_addr : std_logic_vector(addr_w-1 downto 0) := (others => '0');
    signal r_en : std_logic := '0';
    signal r_din : std_logic_vector(63 downto 0) := (others => '0');
    signal r_done : std_logic := '0';

begin

    process(clk)
        variable c_i : integer;
    begin
        if rising_edge(clk) then
            r_en <= '0';
            r_done <= '0';
            if rstn = '0' or start = '1' then
                fill_bank <= 0;
                row <= (others => '0');
                wr_active <= '0';
                tile_base <= unsigned(o_base);
                grp_base <= unsigned(o_base);
                f_cnt <= (others => '0');
            else
                if wr_active = '1' then--write one word; a tile finishing this clock overrides below
                    c_i := to_integer(wr_c);
                    r_en <= '1';
                    r_addr <= std_logic_vector(wr_base+wr_c);
                    for i in 0 to 7 loop
                        r_din(8*i+7 downto 8*i) <= mat(wr_bank*64+c_i*8+i);
                    end loop;
                    wr_c <= wr_c+1;
                    if wr_c = 7 then
                        wr_active <= '0';
                        r_done <= '1';
                    end if;
                end if;

                if in_valid = '1' then
                    for j in 0 to 7 loop
                        mat(fill_bank*64+j*8+to_integer(row)) <= in_data(8*j+7 downto 8*j);
                    end loop;
                    row <= row+1;
                    if in_last = '1' then--tile complete: write it out, fill the other bank
                        row <= (others => '0');
                        fill_bank <= 1-fill_bank;
                        wr_active <= '1';
                        wr_bank <= fill_bank;
                        wr_c <= (others => '0');
                        wr_base <= tile_base;
                        if f_cnt = unsigned(num_f)-1 then
                            f_cnt <= (others => '0');
                            grp_base <= grp_base+unsigned(o_stride);
                            tile_base <= grp_base+unsigned(o_stride);
                        else
                            f_cnt <= f_cnt+1;
                            tile_base <= tile_base+8;
                        end if;
                    end if;
                end if;
            end if;
        end if;
    end process;

    obuf_addr <= r_addr;
    obuf_en <= r_en;
    obuf_we <= r_en;
    obuf_din <= r_din;
    tile_done <= r_done;

end architecture rtl;
