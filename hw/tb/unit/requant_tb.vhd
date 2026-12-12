--self-checking testbench for requant.vhd
--reads hw/tb/vectors/requant_vectors.txt (from hw/tb/gen/gen_requant_vectors.py), one vector per line:
--acc bias mult rshift zp act_min act_max expected
--the driver feeds one vector per clock with pseudo-random idle clocks and sets in_last on every 8th vector,
--the checker reads the same file in order and compares every output value and its last flag

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity requant_tb is
end requant_tb;

architecture sim of requant_tb is

    constant clk_period : time := 10 ns;
    constant vec_file : string := "hw/tb/vectors/requant_vectors.txt";

    signal clk : std_logic := '0';
    signal rstn : std_logic := '0';
    signal done : boolean := false;

    signal in_valid : std_logic := '0';
    signal in_last : std_logic := '0';
    signal in_acc : std_logic_vector(31 downto 0) := (others => '0');
    signal in_bias : std_logic_vector(31 downto 0) := (others => '0');
    signal in_mult : std_logic_vector(31 downto 0) := (others => '0');
    signal in_rshift : std_logic_vector(4 downto 0) := (others => '0');
    signal in_zp : std_logic_vector(7 downto 0) := (others => '0');
    signal in_min : std_logic_vector(7 downto 0) := (others => '0');
    signal in_max : std_logic_vector(7 downto 0) := (others => '0');

    signal out_valid : std_logic;
    signal out_last : std_logic;
    signal out_data : std_logic_vector(7 downto 0);

    signal sent : integer := 0;
    signal checked : integer := 0;

begin

    clk <= not clk after clk_period/2 when not done else '0';

    dut : entity work.requant
        port map(
            clk => clk,
            rstn => rstn,
            in_valid => in_valid,
            in_last => in_last,
            in_acc => in_acc,
            in_bias => in_bias,
            in_mult => in_mult,
            in_rshift => in_rshift,
            in_zp => in_zp,
            in_min => in_min,
            in_max => in_max,
            out_valid => out_valid,
            out_last => out_last,
            out_data => out_data
        );

    driver : process is
        file f : text;
        variable ln : line;
        variable acc, bias, mult, rsh, zp, lo, hi, expv : integer;
        variable lfsr : unsigned(15 downto 0) := x"ace1";
        variable n : integer := 0;
    begin
        file_open(f, vec_file, read_mode);
        rstn <= '0';
        wait for 5*clk_period;
        wait until rising_edge(clk);
        rstn <= '1';
        while not endfile(f) loop
            readline(f, ln);
            read(ln, acc);
            read(ln, bias);
            read(ln, mult);
            read(ln, rsh);
            read(ln, zp);
            read(ln, lo);
            read(ln, hi);
            read(ln, expv);
            lfsr := lfsr(14 downto 0) & (lfsr(15) xor lfsr(13) xor lfsr(12) xor lfsr(10));
            if lfsr(2 downto 0) = "000" then--about one idle clock in eight
                in_valid <= '0';
                wait until rising_edge(clk);
            end if;
            in_valid <= '1';
            if n mod 8 = 7 then
                in_last <= '1';
            else
                in_last <= '0';
            end if;
            in_acc <= std_logic_vector(to_signed(acc, 32));
            in_bias <= std_logic_vector(to_signed(bias, 32));
            in_mult <= std_logic_vector(to_signed(mult, 32));
            in_rshift <= std_logic_vector(to_unsigned(rsh, 5));
            in_zp <= std_logic_vector(to_signed(zp, 8));
            in_min <= std_logic_vector(to_signed(lo, 8));
            in_max <= std_logic_vector(to_signed(hi, 8));
            wait until rising_edge(clk);
            n := n + 1;
            sent <= n;
        end loop;
        in_valid <= '0';
        in_last <= '0';
        file_close(f);
        wait;
    end process;

    checker : process is
        file f : text;
        variable ln : line;
        variable acc, bias, mult, rsh, zp, lo, hi, expv : integer;
        variable n : integer := 0;
        variable errors : integer := 0;
        variable exp_last : std_logic;
        variable idle : integer := 0;
    begin
        file_open(f, vec_file, read_mode);
        loop
            wait until rising_edge(clk);
            if out_valid = '1' then
                assert not endfile(f) report "requant_tb: more outputs than vectors" severity failure;
                readline(f, ln);
                read(ln, acc);
                read(ln, bias);
                read(ln, mult);
                read(ln, rsh);
                read(ln, zp);
                read(ln, lo);
                read(ln, hi);
                read(ln, expv);
                if n mod 8 = 7 then
                    exp_last := '1';
                else
                    exp_last := '0';
                end if;
                if to_integer(signed(out_data)) /= expv or out_last /= exp_last then
                    errors := errors + 1;
                    if errors <= 10 then
                        report "requant_tb: vector " & integer'image(n) & " acc=" & integer'image(acc)
                            & " bias=" & integer'image(bias) & " mult=" & integer'image(mult)
                            & " rshift=" & integer'image(rsh) & " zp=" & integer'image(zp)
                            & " got " & integer'image(to_integer(signed(out_data)))
                            & " expected " & integer'image(expv)
                            severity error;
                    end if;
                end if;
                n := n + 1;
                checked <= n;
                idle := 0;
            else
                idle := idle + 1;
            end if;
            exit when endfile(f) or (n > 0 and idle > 50);
        end loop;
        file_close(f);
        assert errors = 0
            report "requant_tb: " & integer'image(errors) & " mismatches in " & integer'image(n) & " results"
            severity failure;
        assert n = sent
            report "requant_tb: sent " & integer'image(sent) & " vectors but checked " & integer'image(n)
            severity failure;
        report "requant_tb passed (" & integer'image(n) & " results checked)" severity note;
        done <= true;
        wait;
    end process;

end architecture sim;
