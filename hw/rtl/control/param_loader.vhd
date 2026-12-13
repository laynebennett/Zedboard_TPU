--feeds the 8 requant lanes the per-channel parameters of the tile whose rows leave the array
--p_buf entry (128 bits) of output channel n: bias [31:0], mult [63:32], rshift [68:64]
--tile n of a job uses filter group f = n mod num_f, so lane j needs entry p_base + f*8 + j
--
--three banks of 8 entries: while one bank feeds the lanes, the next ones are read ahead
--banks are read back to back (8 clocks each) and land bram_lat clocks later; with k >= 8 a tile's rows come at least
--8 clocks after the previous tile's, so the bank is always full before its first row
--if a row ever arrives before its bank is full, err pulses (it should never happen)
--the bank in use switches on row_last; start empties the banks and restarts at filter group 0

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity param_loader is
    generic(
        addr_w : integer := 10;--p_buf entry address bits
        bram_lat : integer := 1
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;

        start : in std_logic;
        num_f : in std_logic_vector(15 downto 0);
        p_base : in std_logic_vector(addr_w-1 downto 0);

        pbuf_addr : out std_logic_vector(addr_w-1 downto 0);
        pbuf_en : out std_logic;
        pbuf_dout : in std_logic_vector(127 downto 0);

        row_valid : in std_logic;--a result row enters the requant lanes this clock
        row_last : in std_logic;--last row of its tile

        lane_bias : out std_logic_vector(8*32-1 downto 0);--lane j at bits (j+1)*32-1 downto j*32
        lane_mult : out std_logic_vector(8*32-1 downto 0);
        lane_rshift : out std_logic_vector(8*5-1 downto 0);
        err : out std_logic
    );
end param_loader;

architecture rtl of param_loader is

    type word_bank is array (0 to 23) of std_logic_vector(31 downto 0);--bank b, lane j at b*8+j
    type shift_bank is array (0 to 23) of std_logic_vector(4 downto 0);
    signal bias_r : word_bank := (others => (others => '0'));
    signal mult_r : word_bank := (others => (others => '0'));
    signal rsh_r : shift_bank := (others => (others => '0'));
    signal full : std_logic_vector(0 to 2) := (others => '0');

    signal armed : std_logic := '0';--a job has started, keep reading ahead
    signal loading : std_logic := '0';
    signal ld_lane : unsigned(2 downto 0) := (others => '0');
    signal ld_bank : integer range 0 to 2 := 0;--bank being read into
    signal ld_f : unsigned(15 downto 0) := (others => '0');
    signal p_ptr : unsigned(addr_w-1 downto 0) := (others => '0');
    signal use_bank : integer range 0 to 2 := 0;--bank feeding the lanes

    type bank_pipe is array (1 to bram_lat) of integer range 0 to 2;
    type lane_pipe is array (1 to bram_lat) of unsigned(2 downto 0);
    signal rd_v : std_logic_vector(1 to bram_lat) := (others => '0');--a read issued n clocks ago
    signal rd_bank : bank_pipe := (others => 0);
    signal rd_lane : lane_pipe := (others => (others => '0'));

    signal r_err : std_logic := '0';

    function next_bank(b : integer) return integer is
    begin
        if b = 2 then
            return 0;
        end if;
        return b+1;
    end function;

begin

    process(clk)
        variable full_v : std_logic_vector(0 to 2);
        variable idx : integer;
    begin
        if rising_edge(clk) then
            r_err <= '0';
            if rstn = '0' or start = '1' then
                full <= (others => '0');
                armed <= start and rstn;
                loading <= '0';
                ld_lane <= (others => '0');
                ld_bank <= 0;
                ld_f <= (others => '0');
                p_ptr <= unsigned(p_base);
                use_bank <= 0;
                rd_v <= (others => '0');
            else
                full_v := full;

                rd_v(1) <= loading;
                rd_bank(1) <= ld_bank;
                rd_lane(1) <= ld_lane;
                for n in 2 to bram_lat loop
                    rd_v(n) <= rd_v(n-1);
                    rd_bank(n) <= rd_bank(n-1);
                    rd_lane(n) <= rd_lane(n-1);
                end loop;

                if rd_v(bram_lat) = '1' then--read data comes back
                    idx := rd_bank(bram_lat)*8+to_integer(rd_lane(bram_lat));
                    bias_r(idx) <= pbuf_dout(31 downto 0);
                    mult_r(idx) <= pbuf_dout(63 downto 32);
                    rsh_r(idx) <= pbuf_dout(68 downto 64);
                    if rd_lane(bram_lat) = 7 then
                        full_v(rd_bank(bram_lat)) := '1';
                    end if;
                end if;

                if loading = '1' then--this clock's address is being read
                    ld_lane <= ld_lane+1;
                    if ld_lane = 7 then--go straight on to the next bank if it is free: 8 clocks per bank
                        loading <= not full(next_bank(ld_bank));
                        ld_bank <= next_bank(ld_bank);
                        if ld_f = unsigned(num_f)-1 then
                            ld_f <= (others => '0');
                            p_ptr <= unsigned(p_base);
                        else
                            ld_f <= ld_f+1;
                            p_ptr <= p_ptr+1;
                        end if;
                    else
                        p_ptr <= p_ptr+1;
                    end if;
                elsif armed = '1' and full(ld_bank) = '0' then
                    loading <= '1';--the next bank is free, fill it
                end if;

                if row_valid = '1' then
                    if full(use_bank) = '0' then
                        r_err <= '1';
                    end if;
                    if row_last = '1' then
                        full_v(use_bank) := '0';
                        use_bank <= next_bank(use_bank);
                    end if;
                end if;

                full <= full_v;
            end if;
        end if;
    end process;

    pbuf_addr <= std_logic_vector(p_ptr);
    pbuf_en <= loading;
    err <= r_err;

    gen_lane : for j in 0 to 7 generate
        lane_bias((j+1)*32-1 downto j*32) <= bias_r(use_bank*8+j);
        lane_mult((j+1)*32-1 downto j*32) <= mult_r(use_bank*8+j);
        lane_rshift((j+1)*5-1 downto j*5) <= rsh_r(use_bank*8+j);
    end generate;

end architecture rtl;
