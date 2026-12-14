--self-checking integration testbench for hw/rtl/top/tpu_core.vhd
--the four buffers are tb_bram models; the testbench plays the cpu: it loads a_buf, w_buf and
--p_buf through port a, fills the job's o_buf range with a sentinel, programs the registers over
--axi-lite, starts the job, polls status.done and compares every o_buf word with the expected
--pb8 output from hw/tb/vectors/tpu_core_vectors.txt (gen/gen_tpu_core_vectors.py)
--the jobs mix 1x1 jobs and depthwise 3x3 jobs (mode register, section 13)
--also checks version/config, tiles and cycles, the error bit for a bad start, and a soft reset
--in the middle of a job followed by a clean rerun
--prints "tpu_core_tb passed (... words checked)"
--ghdl: see hw/scripts/sim_ghdl.ps1 (run with -gbram_lat=2 to test a registered bram output)

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tpu_core_tb is
    generic(
        bram_lat : integer := 1;
        vec_file : string := "hw/tb/vectors/tpu_core_vectors.txt"
    );
end tpu_core_tb;

architecture sim of tpu_core_tb is

    constant clk_period : time := 10 ns;
    constant sentinel : integer := 90;
    constant timeout_clocks : integer := 200000;

    signal clk : std_logic := '0';
    signal rstn : std_logic := '0';

    signal awvalid : std_logic := '0';
    signal awready : std_logic;
    signal awaddr : std_logic_vector(6 downto 0) := (others => '0');
    signal wvalid : std_logic := '0';
    signal wready : std_logic;
    signal wdata : std_logic_vector(31 downto 0) := (others => '0');
    signal bvalid : std_logic;
    signal bresp : std_logic_vector(1 downto 0);
    signal arvalid : std_logic := '0';
    signal arready : std_logic;
    signal araddr : std_logic_vector(6 downto 0) := (others => '0');
    signal rvalid : std_logic;
    signal rdata : std_logic_vector(31 downto 0);
    signal rresp : std_logic_vector(1 downto 0);

    signal a_addr, w_addr, o_addr, p_addr : std_logic_vector(31 downto 0);
    signal a_din, a_dout, w_din, w_dout, o_din, o_dout : std_logic_vector(63 downto 0);
    signal p_din, p_dout : std_logic_vector(127 downto 0);
    signal a_en, w_en, o_en, p_en : std_logic;
    signal a_we, w_we, o_we : std_logic_vector(7 downto 0);
    signal p_we : std_logic_vector(15 downto 0);
    signal done_irq : std_logic;

    signal ta_addr, tw_addr, to_addr : integer range 0 to 16383 := 0;
    signal tp_addr : integer range 0 to 1023 := 0;
    signal ta_we, tw_we, to_we, tp_we : std_logic := '0';
    signal ta_din, tw_din, to_din : std_logic_vector(63 downto 0) := (others => '0');
    signal tp_din : std_logic_vector(127 downto 0) := (others => '0');
    signal ta_dout, tw_dout, to_dout : std_logic_vector(63 downto 0);
    signal tp_dout : std_logic_vector(127 downto 0);

begin

    clk <= not clk after clk_period/2;

    dut : entity work.tpu_core
        generic map(bram_lat => bram_lat, byte_addr => true)
        port map(
            s_axi_lite_aclk => clk,
            s_axi_lite_aresetn => rstn,
            s_axi_lite_awvalid => awvalid,
            s_axi_lite_awready => awready,
            s_axi_lite_awaddr => awaddr,
            s_axi_lite_awprot => "000",
            s_axi_lite_wvalid => wvalid,
            s_axi_lite_wready => wready,
            s_axi_lite_wdata => wdata,
            s_axi_lite_wstrb => "1111",
            s_axi_lite_bvalid => bvalid,
            s_axi_lite_bready => '1',
            s_axi_lite_bresp => bresp,
            s_axi_lite_arvalid => arvalid,
            s_axi_lite_arready => arready,
            s_axi_lite_araddr => araddr,
            s_axi_lite_arprot => "000",
            s_axi_lite_rvalid => rvalid,
            s_axi_lite_rready => '1',
            s_axi_lite_rdata => rdata,
            s_axi_lite_rresp => rresp,
            bram_a_addr => a_addr, bram_a_clk => open, bram_a_din => a_din, bram_a_dout => a_dout,
            bram_a_en => a_en, bram_a_we => a_we, bram_a_rst => open,
            bram_w_addr => w_addr, bram_w_clk => open, bram_w_din => w_din, bram_w_dout => w_dout,
            bram_w_en => w_en, bram_w_we => w_we, bram_w_rst => open,
            bram_o_addr => o_addr, bram_o_clk => open, bram_o_din => o_din, bram_o_dout => o_dout,
            bram_o_en => o_en, bram_o_we => o_we, bram_o_rst => open,
            bram_p_addr => p_addr, bram_p_clk => open, bram_p_din => p_din, bram_p_dout => p_dout,
            bram_p_en => p_en, bram_p_we => p_we, bram_p_rst => open,
            done_irq => done_irq
        );

    u_abuf : entity work.tb_bram
        generic map(data_w => 64, depth => 16384, lat => bram_lat, shift => 3)
        port map(clk => clk, a_addr => ta_addr, a_we => ta_we, a_din => ta_din, a_dout => ta_dout,
                 b_addr => a_addr, b_en => a_en, b_we => a_we, b_din => a_din, b_dout => a_dout);
    u_wbuf : entity work.tb_bram
        generic map(data_w => 64, depth => 16384, lat => bram_lat, shift => 3)
        port map(clk => clk, a_addr => tw_addr, a_we => tw_we, a_din => tw_din, a_dout => tw_dout,
                 b_addr => w_addr, b_en => w_en, b_we => w_we, b_din => w_din, b_dout => w_dout);
    u_obuf : entity work.tb_bram
        generic map(data_w => 64, depth => 16384, lat => bram_lat, shift => 3)
        port map(clk => clk, a_addr => to_addr, a_we => to_we, a_din => to_din, a_dout => to_dout,
                 b_addr => o_addr, b_en => o_en, b_we => o_we, b_din => o_din, b_dout => o_dout);
    u_pbuf : entity work.tb_bram
        generic map(data_w => 128, depth => 1024, lat => bram_lat, shift => 4)
        port map(clk => clk, a_addr => tp_addr, a_we => tp_we, a_din => tp_din, a_dout => tp_dout,
                 b_addr => p_addr, b_en => p_en, b_we => p_we, b_din => p_din, b_dout => p_dout);

    main : process
        file vf : text;
        variable ln : line;
        variable njobs, n, addr, v : integer;
        variable g, k, f, a_base, w_base, o_base, o_stride, p_base, zp, amin, amax : integer;
        variable mode, in_w, in_h, stride, pad, in_zp, in_wg, out_wg, y0, out_y0, chans : integer;
        variable bias, mult, rsh : integer;
        variable word : std_logic_vector(63 downto 0);
        variable rd : std_logic_vector(31 downto 0);
        variable errors : integer := 0;
        variable checked : integer := 0;
        variable polls : integer;

        type int_array is array (natural range <>) of integer;
        variable exp_addr : int_array(0 to 16383);
        type word_array is array (natural range <>) of std_logic_vector(63 downto 0);
        variable exp_word : word_array(0 to 16383);
        variable n_exp : integer;

        procedure tick is
        begin
            wait until rising_edge(clk);
        end procedure;

        procedure axi_write(a : integer; d : std_logic_vector(31 downto 0)) is
        begin
            awaddr <= std_logic_vector(to_unsigned(a, 7));
            wdata <= d;
            awvalid <= '1';
            wvalid <= '1';
            loop
                tick;
                exit when awready = '1';
            end loop;
            awvalid <= '0';
            wvalid <= '0';
            loop
                tick;
                exit when bvalid = '1';
            end loop;
        end procedure;

        procedure axi_write(a : integer; d : integer) is
        begin
            axi_write(a, std_logic_vector(to_signed(d, 32)));
        end procedure;

        procedure axi_read(a : integer; d : out std_logic_vector(31 downto 0)) is
        begin
            araddr <= std_logic_vector(to_unsigned(a, 7));
            arvalid <= '1';
            loop
                tick;
                exit when arready = '1';
            end loop;
            arvalid <= '0';
            loop
                tick;
                exit when rvalid = '1';
            end loop;
            d := rdata;
        end procedure;

        procedure read_word(variable l : inout line; w : out std_logic_vector(63 downto 0)) is
            variable b : integer;
        begin
            for i in 0 to 7 loop
                read(l, b);
                w(8*i+7 downto 8*i) := std_logic_vector(to_signed(b, 8));
            end loop;
        end procedure;

        procedure check(cond : boolean; msg : string) is
        begin
            if not cond then
                errors := errors+1;
                report msg severity error;
            end if;
        end procedure;

        procedure fill_sentinel is
        begin
            for i in 0 to n_exp-1 loop
                to_addr <= exp_addr(i);
                to_din <= (others => '0');
                for b in 0 to 7 loop
                    to_din(8*b+7 downto 8*b) <= std_logic_vector(to_signed(sentinel, 8));
                end loop;
                to_we <= '1';
                tick;
            end loop;
            to_we <= '0';
        end procedure;

        procedure program_job is
        begin
            axi_write(16#10#, g);
            axi_write(16#14#, k);
            axi_write(16#18#, f);
            axi_write(16#1c#, a_base);
            axi_write(16#20#, w_base);
            axi_write(16#24#, o_base);
            axi_write(16#28#, o_stride);
            axi_write(16#2c#, p_base);
            axi_write(16#30#, x"00" & std_logic_vector(to_signed(amax, 8)) & std_logic_vector(to_signed(amin, 8))
                              & std_logic_vector(to_signed(zp, 8)));
            axi_write(16#3c#, mode);
            if mode = 1 then
                axi_write(16#40#, in_w);
                axi_write(16#44#, in_h);
                axi_write(16#48#, stride);
                axi_write(16#4c#, in_zp);
                axi_write(16#50#, y0);
                axi_write(16#54#, out_y0);
            end if;
        end procedure;

        procedure wait_done(job : integer) is
        begin
            polls := 0;
            loop
                axi_read(16#04#, rd);
                exit when rd(1) = '1';
                polls := polls+1;
                if polls*6 > timeout_clocks then
                    report "job " & integer'image(job) & ": timed out waiting for done" severity failure;
                end if;
            end loop;
            check(rd(0) = '0', "job " & integer'image(job) & ": busy still set with done");
            check(rd(2) = '0', "job " & integer'image(job) & ": error bit set");
            check(done_irq = '1', "job " & integer'image(job) & ": done_irq low");
        end procedure;

        procedure compare_output(job : integer) is
            variable got : std_logic_vector(63 downto 0);
        begin
            for i in 0 to n_exp-1 loop
                to_addr <= exp_addr(i);
                wait for 1 ns;
                got := to_dout;
                checked := checked+1;
                if got /= exp_word(i) then
                    errors := errors+1;
                    if errors <= 20 then
                        report "job " & integer'image(job) & ": o_buf word " & integer'image(exp_addr(i))
                            & " is " & to_hstring(got) & ", expected " & to_hstring(exp_word(i)) severity error;
                    end if;
                end if;
            end loop;
            tick;
        end procedure;

    begin
        rstn <= '0';
        for i in 1 to 5 loop
            tick;
        end loop;
        rstn <= '1';
        tick;

        axi_read(16#08#, rd);
        check(rd = x"00020000", "version is " & to_hstring(rd));
        axi_read(16#0c#, rd);
        check(rd = x"00000808", "config is " & to_hstring(rd));

        file_open(vf, vec_file, read_mode);
        readline(vf, ln);
        read(ln, njobs);

        for job in 0 to njobs-1 loop
            readline(vf, ln);
            read(ln, mode); read(ln, g); read(ln, k); read(ln, f); read(ln, a_base); read(ln, w_base);
            read(ln, o_base); read(ln, o_stride); read(ln, p_base); read(ln, zp); read(ln, amin); read(ln, amax);
            if mode = 1 then
                readline(vf, ln);
                read(ln, in_w); read(ln, in_h); read(ln, stride); read(ln, pad); read(ln, in_zp);
                read(ln, in_wg); read(ln, out_wg); read(ln, y0); read(ln, out_y0); read(ln, chans);
            end if;

            readline(vf, ln);
            read(ln, n);
            for i in 1 to n loop
                readline(vf, ln);
                read(ln, addr);
                read_word(ln, word);
                ta_addr <= addr; ta_din <= word; ta_we <= '1';
                tick;
            end loop;
            ta_we <= '0';

            readline(vf, ln);
            read(ln, n);
            for i in 1 to n loop
                readline(vf, ln);
                read(ln, addr);
                read_word(ln, word);
                tw_addr <= addr; tw_din <= word; tw_we <= '1';
                tick;
            end loop;
            tw_we <= '0';

            readline(vf, ln);
            read(ln, n);
            for i in 1 to n loop
                readline(vf, ln);
                read(ln, addr); read(ln, bias); read(ln, mult); read(ln, rsh);
                tp_addr <= addr;
                tp_din <= (others => '0');
                tp_din(31 downto 0) <= std_logic_vector(to_signed(bias, 32));
                tp_din(63 downto 32) <= std_logic_vector(to_signed(mult, 32));
                tp_din(68 downto 64) <= std_logic_vector(to_unsigned(rsh, 5));
                tp_we <= '1';
                tick;
            end loop;
            tp_we <= '0';

            readline(vf, ln);
            read(ln, n_exp);
            for i in 0 to n_exp-1 loop
                readline(vf, ln);
                read(ln, exp_addr(i));
                read_word(ln, exp_word(i));
            end loop;

            fill_sentinel;
            program_job;
            axi_write(16#00#, 1);
            wait_done(job);

            axi_read(16#38#, rd);
            check(to_integer(unsigned(rd)) = g*f, "job " & integer'image(job) & ": tiles = "
                  & integer'image(to_integer(unsigned(rd))) & ", expected " & integer'image(g*f));
            axi_read(16#34#, rd);
            report "job " & integer'image(job) & " (mode " & integer'image(mode) & "): " & integer'image(g*f)
                & " tiles of k = " & integer'image(k)
                & " in " & integer'image(to_integer(unsigned(rd))) & " clocks (" & integer'image(g*f*k)
                & " clocks of beats)";
            check(to_integer(unsigned(rd)) >= g*f*k and to_integer(unsigned(rd)) < g*f*k+60,
                  "job " & integer'image(job) & ": cycle count out of range");

            compare_output(job);

            axi_write(16#04#, 2);--clear done
            axi_read(16#04#, rd);
            check(rd(1) = '0', "done did not clear");
        end loop;
        file_close(vf);

        --bad start: k < 8 in 1x1 mode must not start a job and must set the error bit
        axi_write(16#3c#, 0);
        axi_write(16#14#, 4);
        axi_write(16#00#, 1);
        for i in 1 to 3 loop--the error bit is set 2 clocks after the start pulse
            tick;
        end loop;
        axi_read(16#04#, rd);
        check(rd(0) = '0' and rd(2) = '1', "bad start: status is " & to_hstring(rd));
        axi_write(16#04#, 4);
        axi_read(16#04#, rd);
        check(rd(2) = '0', "error did not clear");

        --soft reset in the middle of the last job, then rerun it
        axi_write(16#3c#, mode);
        axi_write(16#14#, k);
        fill_sentinel;
        axi_write(16#00#, 1);
        for i in 1 to 100 loop
            tick;
        end loop;
        axi_read(16#04#, rd);
        check(rd(0) = '1', "soft reset test: job not busy");
        axi_write(16#00#, 2);
        for i in 1 to 3 loop--the soft reset is registered, busy drops 3 clocks after the write
            tick;
        end loop;
        axi_read(16#04#, rd);
        check(rd(0) = '0', "soft reset did not stop the job");
        axi_read(16#14#, rd);
        check(to_integer(unsigned(rd)) = k, "soft reset cleared the registers");
        fill_sentinel;
        axi_write(16#00#, 1);
        wait_done(njobs);
        compare_output(njobs);

        assert errors = 0 report "tpu_core_tb FAILED with " & integer'image(errors) & " errors" severity failure;
        report "tpu_core_tb passed (" & integer'image(checked) & " o_buf words checked, bram_lat = "
            & integer'image(bram_lat) & ")";
        std.env.finish;
    end process;

end architecture sim;
