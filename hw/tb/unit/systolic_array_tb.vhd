--self-checking testbench for hw/rtl/array/systolic_array.vhd (8 x 8)
--tile 0: a = identity (k = 8), so c must equal b
--tile 1: every operand -128 with k = 48, the largest products (c = 48*16384 = 786432)
--then n_random tiles with random int8 matrices, random k in rows..k_max, random bubbles
--inside tiles, and tiles sent either back to back or with a random gap
--every result row is checked against c = a*b computed here; prints "systolic_array_tb passed"
--ghdl: see hw/scripts/sim_ghdl.ps1

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

entity systolic_array_tb is
end systolic_array_tb;

architecture sim of systolic_array_tb is

    constant rows : integer := 8;
    constant cols : integer := 8;
    constant row_w : integer := 3;
    constant k_max : integer := 48;
    constant n_random : integer := 200;
    constant n_tiles : integer := 2+n_random;
    constant clk_period : time := 10 ns;

    signal clk : std_logic := '0';
    signal rstn : std_logic := '0';
    signal in_valid : std_logic := '0';
    signal in_last : std_logic := '0';
    signal in_a : std_logic_vector(rows*8-1 downto 0) := (others => '0');
    signal in_b : std_logic_vector(cols*8-1 downto 0) := (others => '0');
    signal out_valid : std_logic;
    signal out_last : std_logic;
    signal out_row : std_logic_vector(row_w-1 downto 0);
    signal out_data : std_logic_vector(cols*32-1 downto 0);

    type int_array is array (natural range <>) of integer;
    signal exp_c : int_array(0 to n_tiles*rows*cols-1) := (others => 0);--c of tile t, row i, col j at t*rows*cols+i*cols+j
    signal tiles_done : integer := 0;

begin

    clk <= not clk after clk_period/2;

    dut : entity work.systolic_array
        generic map(rows => rows, cols => cols, data_w => 8)
        port map(
            clk => clk,
            rstn => rstn,
            in_valid => in_valid,
            in_last => in_last,
            in_a => in_a,
            in_b => in_b,
            out_valid => out_valid,
            out_last => out_last,
            out_row => out_row,
            out_data => out_data
        );

    driver : process
        type a_matrix is array (0 to rows-1, 0 to k_max-1) of integer;
        type b_matrix is array (0 to k_max-1, 0 to cols-1) of integer;
        variable a : a_matrix;
        variable b : b_matrix;
        variable k : integer;
        variable sum : integer;
        variable seed1 : positive := 487;
        variable seed2 : positive := 587;
        variable r : real;

        impure function rand_int8 return integer is
        begin
            uniform(seed1, seed2, r);
            return integer(floor(r*256.0))-128;
        end function;

        procedure tick(n : integer) is
        begin
            for i in 1 to n loop
                wait until rising_edge(clk);
            end loop;
        end procedure;

        procedure send_tile(t : integer; bubbles : boolean) is--record the expected c, then stream k beats
        begin
            for i in 0 to rows-1 loop
                for j in 0 to cols-1 loop
                    sum := 0;
                    for kk in 0 to k-1 loop
                        sum := sum+a(i, kk)*b(kk, j);
                    end loop;
                    exp_c(t*rows*cols+i*cols+j) <= sum;
                end loop;
            end loop;
            for kk in 0 to k-1 loop
                if bubbles then
                    uniform(seed1, seed2, r);
                    if r < 0.2 then--a bubble: nothing valid this clock
                        in_valid <= '0';
                        in_last <= '0';
                        uniform(seed1, seed2, r);
                        tick(1+integer(floor(r*3.0)));
                    end if;
                end if;
                for i in 0 to rows-1 loop
                    in_a((i+1)*8-1 downto i*8) <= std_logic_vector(to_signed(a(i, kk), 8));
                end loop;
                for j in 0 to cols-1 loop
                    in_b((j+1)*8-1 downto j*8) <= std_logic_vector(to_signed(b(kk, j), 8));
                end loop;
                in_valid <= '1';
                if kk = k-1 then
                    in_last <= '1';
                else
                    in_last <= '0';
                end if;
                tick(1);
            end loop;
            in_valid <= '0';
            in_last <= '0';
        end procedure;

    begin
        rstn <= '0';
        tick(4);
        rstn <= '1';
        tick(2);

        k := 8;--tile 0: identity
        for i in 0 to rows-1 loop
            for kk in 0 to k-1 loop
                if i = kk then
                    a(i, kk) := 1;
                else
                    a(i, kk) := 0;
                end if;
            end loop;
        end loop;
        for kk in 0 to k-1 loop
            for j in 0 to cols-1 loop
                b(kk, j) := rand_int8;
            end loop;
        end loop;
        send_tile(0, false);

        k := k_max;--tile 1: extremes, sent back to back with tile 0
        for kk in 0 to k-1 loop
            for i in 0 to rows-1 loop
                a(i, kk) := -128;
            end loop;
            for j in 0 to cols-1 loop
                b(kk, j) := -128;
            end loop;
        end loop;
        send_tile(1, false);

        for t in 2 to n_tiles-1 loop--random tiles
            uniform(seed1, seed2, r);
            k := rows+integer(floor(r*real(k_max-rows+1)));
            for kk in 0 to k-1 loop
                for i in 0 to rows-1 loop
                    a(i, kk) := rand_int8;
                end loop;
                for j in 0 to cols-1 loop
                    b(kk, j) := rand_int8;
                end loop;
            end loop;
            uniform(seed1, seed2, r);
            if r < 0.5 then--half the tiles get a gap before them, half follow with no gap
                uniform(seed1, seed2, r);
                tick(1+integer(floor(r*20.0)));
            end if;
            send_tile(t, true);
        end loop;
        wait;
    end process;

    monitor : process
        variable t : integer := 0;
        variable i : integer := 0;
        variable got : integer;
        variable want : integer;
    begin
        wait until rising_edge(clk);
        if out_valid = '1' then
            assert t < n_tiles report "unexpected result row after the last tile" severity failure;
            assert to_integer(unsigned(out_row)) = i
                report "tile " & integer'image(t) & ": out_row " & integer'image(to_integer(unsigned(out_row)))
                       & ", expected " & integer'image(i)
                severity failure;
            assert (out_last = '1') = (i = rows-1)
                report "tile " & integer'image(t) & " row " & integer'image(i) & ": wrong out_last"
                severity failure;
            for j in 0 to cols-1 loop
                got := to_integer(signed(out_data((j+1)*32-1 downto j*32)));
                want := exp_c(t*rows*cols+i*cols+j);
                assert got = want
                    report "tile " & integer'image(t) & " c[" & integer'image(i) & "][" & integer'image(j)
                           & "]: got " & integer'image(got) & ", expected " & integer'image(want)
                    severity failure;
            end loop;
            if i = rows-1 then
                i := 0;
                t := t+1;
                tiles_done <= t;
                if t = n_tiles then
                    report "systolic_array_tb passed (" & integer'image(n_tiles) & " tiles, "
                           & integer'image(n_tiles*rows*cols) & " results checked)" severity note;
                    std.env.stop;
                end if;
            else
                i := i+1;
            end if;
        end if;
    end process;

    timeout : process
    begin
        wait for 5 ms;
        report "timeout: " & integer'image(tiles_done) & " of " & integer'image(n_tiles) & " tiles finished"
            severity failure;
        wait;
    end process;

end architecture sim;
