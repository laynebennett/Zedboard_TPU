--pipelined int8 axi-stream mac, from the cpre 487/587 lab 3 piped_mac template
--sd_axis_tdata = {a, b}, both signed; the packet sum of a*b is emitted on the tlast beat
--a tuser beat adds sign-extended tdata instead of a*b (initial value), only when c_use_init is true
--written so vivado can fit the whole mac in one dsp48e1: a/b regs, product reg, and acc as the p register
--ii = 1 beat per clock, latency = 3 clocks, int32 accumulator wraps like c int32
--back-pressure on mo_axis stalls every stage and drops sd_axis_tready

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity piped_mac is
    generic(
        c_data_width : integer := 8;--operand width
        c_use_init : boolean := true--false removes the tuser path so the multiply feeds the accumulator directly
    );
    port(
        aclk : in std_logic;
        aresetn : in std_logic;--active-low synchronous reset

        sd_axis_tready : out std_logic;
        sd_axis_tdata : in std_logic_vector(c_data_width*2-1 downto 0);--{a, b}
        sd_axis_tlast : in std_logic;--last beat of the packet
        sd_axis_tuser : in std_logic;--beat is an initial value, not a product
        sd_axis_tvalid : in std_logic;
        sd_axis_tid : in std_logic_vector(7 downto 0);

        mo_axis_tvalid : out std_logic;
        mo_axis_tdata : out std_logic_vector(31 downto 0);--packet sum
        mo_axis_tlast : out std_logic;
        mo_axis_tready : in std_logic;
        mo_axis_tid : out std_logic_vector(7 downto 0)--tid of the tlast beat
    );

    attribute sigis : string;
    attribute sigis of aclk : signal is "clk";

end piped_mac;

architecture behavioral of piped_mac is

    constant w : integer := c_data_width;
    constant acc_w : integer := 32;

    attribute use_dsp : string;--vivado otherwise builds small 8x8 multipliers from luts
    attribute use_dsp of behavioral : architecture is "yes";--multiply and accumulate share one dsp48

    signal advance : std_logic;--whole pipe moves when the output register is free

    signal s0_valid : std_logic;--stage 0: input register
    signal s0_last : std_logic;
    signal s0_user : std_logic;
    signal s0_id : std_logic_vector(7 downto 0);
    signal s0_a : signed(w-1 downto 0);
    signal s0_b : signed(w-1 downto 0);
    signal s0_init : signed(2*w-1 downto 0);

    signal s1_valid : std_logic;--stage 1: product register
    signal s1_last : std_logic;
    signal s1_id : std_logic_vector(7 downto 0);
    signal s1_p : signed(2*w-1 downto 0);

    signal acc : signed(acc_w-1 downto 0);--stage 2: accumulator, also the output data (the dsp has one p register)
    signal acc_clear : std_logic;--next beat starts a new packet
    signal o_valid : std_logic;
    signal o_id : std_logic_vector(7 downto 0);

begin

    advance <= (not o_valid) or mo_axis_tready;
    sd_axis_tready <= advance;

    mo_axis_tvalid <= o_valid;
    mo_axis_tdata <= std_logic_vector(acc);--holds the packet sum while o_valid is high, because the pipe stalls until it is taken
    mo_axis_tlast <= o_valid;--every result is a whole packet
    mo_axis_tid <= o_id;

    process(aclk) is
        variable sum : signed(acc_w-1 downto 0);
    begin
        if rising_edge(aclk) then
            if aresetn = '0' then
                s0_valid <= '0';
                s0_last <= '0';
                s0_user <= '0';
                s0_id <= (others => '0');
                s0_a <= (others => '0');
                s0_b <= (others => '0');
                s0_init <= (others => '0');
                s1_valid <= '0';
                s1_last <= '0';
                s1_id <= (others => '0');
                s1_p <= (others => '0');
                acc <= (others => '0');
                acc_clear <= '1';
                o_valid <= '0';
                o_id <= (others => '0');

            elsif advance = '1' then
                s0_valid <= sd_axis_tvalid;--stage 0: capture a beat
                if sd_axis_tvalid = '1' then
                    s0_last <= sd_axis_tlast;
                    s0_user <= sd_axis_tuser;
                    s0_id <= sd_axis_tid;
                    s0_a <= signed(sd_axis_tdata(2*w-1 downto w));
                    s0_b <= signed(sd_axis_tdata(w-1 downto 0));
                    s0_init <= signed(sd_axis_tdata);
                end if;

                s1_valid <= s0_valid;--stage 1: multiply, or pass the initial value
                if s0_valid = '1' then
                    s1_last <= s0_last;
                    s1_id <= s0_id;
                    if c_use_init and s0_user = '1' then
                        s1_p <= s0_init;
                    else
                        s1_p <= s0_a * s0_b;
                    end if;
                end if;

                o_valid <= '0';--stage 2: accumulate, emit on last
                if s1_valid = '1' then
                    if acc_clear = '1' then
                        sum := resize(s1_p, acc_w);
                    else
                        sum := acc + resize(s1_p, acc_w);
                    end if;
                    acc <= sum;
                    acc_clear <= s1_last;
                    if s1_last = '1' then
                        o_valid <= '1';
                        o_id <= s1_id;
                    end if;
                end if;
            end if;
        end if;
    end process;

end architecture behavioral;
