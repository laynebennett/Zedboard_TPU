--self-checking testbench for hw/rtl/mac/piped_mac.vhd
--part 1: the directed cases from the lab 3 8-bit test script (piped_mac_tb.do) plus a signed-extremes case
--part 2: n_random random packets (random int8 operands, lengths 1..max_len, random tuser init beats,
--random tvalid gaps and random mo_axis_tready back-pressure) checked against a model computed here
--prints "piped_mac_tb passed" or stops with a failure
--ghdl: see hw/scripts/sim_ghdl.ps1

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

entity piped_mac_tb is
end piped_mac_tb;

architecture sim of piped_mac_tb is

    constant clk_period : time := 10 ns;
    constant n_random : integer := 400;
    constant max_len : integer := 40;
    constant n_directed : integer := 8;--results produced by part 1
    constant n_total : integer := n_directed+n_random;

    signal clk : std_logic := '0';
    signal rstn : std_logic := '0';
    signal s_ready : std_logic;
    signal s_data : std_logic_vector(15 downto 0) := (others => '0');
    signal s_last : std_logic := '0';
    signal s_user : std_logic := '0';
    signal s_valid : std_logic := '0';
    signal s_id : std_logic_vector(7 downto 0) := (others => '0');
    signal m_valid : std_logic;
    signal m_data : std_logic_vector(31 downto 0);
    signal m_last : std_logic;
    signal m_ready : std_logic;
    signal m_ready_dir : std_logic := '1';--driven by the driver in part 1
    signal m_ready_rnd : std_logic := '1';--driven by the back-pressure process in part 2
    signal m_id : std_logic_vector(7 downto 0);

    type int_array is array (natural range <>) of integer;
    signal expected : int_array(0 to n_total-1) := (others => 0);--filled before each packet is sent
    signal expected_id : int_array(0 to n_total-1) := (others => 0);
    signal n_received : integer := 0;
    signal random_phase : boolean := false;

    function pack(a, b : integer) return std_logic_vector is
    begin
        return std_logic_vector(to_signed(a, 8)) & std_logic_vector(to_signed(b, 8));
    end function;

begin

    clk <= not clk after clk_period/2;
    m_ready <= m_ready_rnd when random_phase else m_ready_dir;

    dut : entity work.piped_mac
        generic map(c_data_width => 8)
        port map(
            aclk => clk,
            aresetn => rstn,
            sd_axis_tready => s_ready,
            sd_axis_tdata => s_data,
            sd_axis_tlast => s_last,
            sd_axis_tuser => s_user,
            sd_axis_tvalid => s_valid,
            sd_axis_tid => s_id,
            mo_axis_tvalid => m_valid,
            mo_axis_tdata => m_data,
            mo_axis_tlast => m_last,
            mo_axis_tready => m_ready,
            mo_axis_tid => m_id
        );

    driver : process
        variable seed1 : positive := 487;
        variable seed2 : positive := 487;
        variable r : real;
        variable n_exp : integer := 0;

        procedure beat(data : std_logic_vector(15 downto 0); last, user : std_logic; id : integer) is--waits until accepted
        begin
            s_data <= data;
            s_last <= last;
            s_user <= user;
            s_id <= std_logic_vector(to_unsigned(id, 8));
            s_valid <= '1';
            loop
                wait until rising_edge(clk);
                exit when s_ready = '1';
            end loop;
            s_valid <= '0';
        end procedure;

        procedure idle(n : integer) is
        begin
            s_valid <= '0';
            for i in 1 to n loop
                wait until rising_edge(clk);
            end loop;
        end procedure;

        procedure expect(value, id : integer) is
        begin
            expected(n_exp) <= value;
            expected_id(n_exp) <= id;
            n_exp := n_exp+1;
        end procedure;

        variable len, a, b, init, total, id : integer;
        variable use_init : boolean;
        variable last_v : std_logic;
    begin
        rstn <= '0';
        idle(3);
        rstn <= '1';
        idle(2);

        expect(1, 1);--1. single operation: 1*1
        beat(x"0101", '1', '0', 1);
        idle(5);
        expect(2, 2);--2. double operation: 1*1 + 1*1
        beat(x"0101", '0', '0', 2);
        beat(x"0101", '1', '0', 2);
        idle(5);
        expect(6, 3);--3. back-to-back single operations: 2*3, then 2*2
        expect(4, 4);
        beat(x"0203", '1', '0', 3);
        beat(x"0202", '1', '0', 4);
        idle(5);
        expect(10, 6);--4. initial load: init 1, then 3*3
        beat(x"0001", '0', '1', 5);
        beat(x"0303", '1', '0', 6);
        idle(5);
        expect(9, 9);--5. multi operation with gaps: 1*1 + 1*2 + 2*3
        beat(x"0101", '0', '0', 7);
        idle(1);
        beat(x"0102", '0', '0', 8);
        idle(3);
        beat(x"0203", '1', '0', 9);
        idle(5);
        expect(8, 10);--6. back-pressure: 2*4 while the output is stalled for 3 clocks
        m_ready_dir <= '0';
        beat(x"0204", '1', '0', 10);
        idle(3);
        m_ready_dir <= '1';
        idle(5);
        expect(128, 11);--7. signed extremes: -128*-128 + 127*-128 = 128
        beat(pack(-128, -128), '0', '0', 11);
        beat(pack(127, -128), '1', '0', 11);
        idle(5);

        assert n_exp = n_directed report "n_directed constant is wrong" severity failure;

        random_phase <= true;
        for p in 0 to n_random-1 loop
            uniform(seed1, seed2, r);
            len := 1+integer(floor(r*real(max_len)));
            uniform(seed1, seed2, r);
            use_init := r < 0.3;
            id := p mod 256;
            total := 0;
            for k in 0 to len-1 loop
                if k = len-1 then--the expected total is recorded before the tlast beat is sent
                    last_v := '1';
                else
                    last_v := '0';
                end if;
                if k = 0 and use_init then
                    uniform(seed1, seed2, r);
                    init := integer(floor(r*65536.0))-32768;
                    total := total+init;
                    if last_v = '1' then
                        expect(total, id);
                    end if;
                    beat(std_logic_vector(to_signed(init, 16)), last_v, '1', id);
                else
                    uniform(seed1, seed2, r);
                    a := integer(floor(r*256.0))-128;
                    uniform(seed1, seed2, r);
                    b := integer(floor(r*256.0))-128;
                    total := total+a*b;
                    if last_v = '1' then
                        expect(total, id);
                    end if;
                    beat(pack(a, b), last_v, '0', id);
                end if;
                uniform(seed1, seed2, r);
                if r < 0.25 then--random input gap
                    uniform(seed1, seed2, r);
                    idle(1+integer(floor(r*3.0)));
                end if;
            end loop;
        end loop;
        wait;
    end process;

    backpressure : process--random mo_axis_tready during part 2
        variable seed1 : positive := 99;
        variable seed2 : positive := 99;
        variable r : real;
    begin
        wait until random_phase;
        while n_received < n_total loop
            wait until rising_edge(clk);
            uniform(seed1, seed2, r);
            if r < 0.3 then
                m_ready_rnd <= '0';
            else
                m_ready_rnd <= '1';
            end if;
        end loop;
        m_ready_rnd <= '1';
        wait;
    end process;

    monitor : process
        variable n : integer := 0;
        variable held_data : std_logic_vector(31 downto 0);
        variable held : boolean := false;
    begin
        wait until rising_edge(clk);
        if held then--axi-stream rule: once tvalid is high, data holds until accepted
            assert m_valid = '1' and m_data = held_data
                report "output changed or dropped while stalled" severity failure;
        end if;
        held := m_valid = '1' and m_ready = '0';
        held_data := m_data;

        if m_valid = '1' and m_ready = '1' then
            assert n < n_total report "unexpected extra output" severity failure;
            assert to_integer(signed(m_data)) = expected(n)
                report "result " & integer'image(n) & ": got " & integer'image(to_integer(signed(m_data)))
                       & ", expected " & integer'image(expected(n))
                severity failure;
            assert to_integer(unsigned(m_id)) = expected_id(n)
                report "result " & integer'image(n) & ": tid " & integer'image(to_integer(unsigned(m_id)))
                       & ", expected " & integer'image(expected_id(n))
                severity failure;
            assert m_last = '1' report "tlast not set on result" severity failure;
            n := n+1;
            n_received <= n;
            if n = n_total then
                report "piped_mac_tb passed (" & integer'image(n_total) & " results checked)" severity note;
                std.env.stop;
            end if;
        end if;
    end process;

    timeout : process
    begin
        wait for 2 ms;
        report "timeout: received " & integer'image(n_received) & " of " & integer'image(n_total) severity failure;
        wait;
    end process;

end architecture sim;
