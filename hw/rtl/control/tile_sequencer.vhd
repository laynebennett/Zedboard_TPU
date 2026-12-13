--runs one job: for g in 0..g-1, for f in 0..f-1, for k in 0..k-1 it reads
--a_buf[a_base + g*k + k] and w_buf[w_base + f*k + k] and hands them to the array as one beat
--tiles follow each other with no gap, in_last marks beat k-1 of every tile
--addresses are kept as running pointers, so there are no multipliers
--the bram read latency (bram_lat clocks) is matched by delaying valid and last
--a start while a job is still being issued is ignored

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tile_sequencer is
    generic(
        addr_w : integer := 14;--a_buf / w_buf word address bits
        bram_lat : integer := 1--clocks from address to data
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;

        start : in std_logic;
        num_g : in std_logic_vector(15 downto 0);
        num_k : in std_logic_vector(11 downto 0);
        num_f : in std_logic_vector(15 downto 0);
        a_base : in std_logic_vector(addr_w-1 downto 0);
        w_base : in std_logic_vector(addr_w-1 downto 0);
        issuing : out std_logic;--high while beats are being read

        abuf_addr : out std_logic_vector(addr_w-1 downto 0);
        abuf_en : out std_logic;
        abuf_dout : in std_logic_vector(63 downto 0);
        wbuf_addr : out std_logic_vector(addr_w-1 downto 0);
        wbuf_en : out std_logic;
        wbuf_dout : in std_logic_vector(63 downto 0);

        arr_valid : out std_logic;
        arr_last : out std_logic;
        arr_a : out std_logic_vector(63 downto 0);
        arr_b : out std_logic_vector(63 downto 0)
    );
end tile_sequencer;

architecture rtl of tile_sequencer is

    signal run : std_logic := '0';
    signal k : unsigned(11 downto 0) := (others => '0');
    signal f : unsigned(15 downto 0) := (others => '0');
    signal g : unsigned(15 downto 0) := (others => '0');
    signal a_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--address of this clock's a read
    signal a_tile : unsigned(addr_w-1 downto 0) := (others => '0');--first a address of the current pixel group
    signal w_ptr : unsigned(addr_w-1 downto 0) := (others => '0');

    signal v_pipe : std_logic_vector(1 to bram_lat) := (others => '0');--index n: read issued n clocks ago
    signal l_pipe : std_logic_vector(1 to bram_lat) := (others => '0');

begin

    process(clk)
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                run <= '0';
                v_pipe <= (others => '0');
                l_pipe <= (others => '0');
            else
                v_pipe(1) <= run;
                l_pipe(1) <= '0';
                for n in 2 to bram_lat loop
                    v_pipe(n) <= v_pipe(n-1);
                    l_pipe(n) <= l_pipe(n-1);
                end loop;

                if run = '0' then
                    if start = '1' and unsigned(num_g) /= 0 and unsigned(num_f) /= 0 and unsigned(num_k) /= 0 then
                        run <= '1';
                        k <= (others => '0');
                        f <= (others => '0');
                        g <= (others => '0');
                        a_ptr <= unsigned(a_base);
                        a_tile <= unsigned(a_base);
                        w_ptr <= unsigned(w_base);
                    end if;
                else
                    if k = unsigned(num_k)-1 then--last beat of the tile
                        l_pipe(1) <= '1';
                        k <= (others => '0');
                        if f = unsigned(num_f)-1 then--next pixel group: a moves on, w starts over
                            f <= (others => '0');
                            a_ptr <= a_ptr+1;
                            a_tile <= a_ptr+1;
                            w_ptr <= unsigned(w_base);
                            if g = unsigned(num_g)-1 then
                                run <= '0';
                            else
                                g <= g+1;
                            end if;
                        else--next filter group: same pixels again, w moves on
                            f <= f+1;
                            a_ptr <= a_tile;
                            w_ptr <= w_ptr+1;
                        end if;
                    else
                        k <= k+1;
                        a_ptr <= a_ptr+1;
                        w_ptr <= w_ptr+1;
                    end if;
                end if;
            end if;
        end if;
    end process;

    issuing <= run;
    abuf_addr <= std_logic_vector(a_ptr);
    wbuf_addr <= std_logic_vector(w_ptr);
    abuf_en <= run;
    wbuf_en <= run;

    arr_valid <= v_pipe(bram_lat);
    arr_last <= l_pipe(bram_lat);
    arr_a <= abuf_dout;
    arr_b <= wbuf_dout;

end architecture rtl;
