--tpu accelerator core: register file, tile sequencer, 8x8 systolic array, param loader,
--8 requant lanes and output transpose (docs/architecture/tpu_architecture.md section 5)
--the four buffers are blk_mem_gen ip in the block design; this core drives their port b
--a_buf, w_buf, o_buf: 64-bit words; p_buf: 128-bit entries
--with byte_addr = true the bram addresses are byte addresses (blk_mem_gen in bram controller
--mode, which an axi bram controller on port a needs); with false they are word addresses
--one clock (s_axi_lite_aclk) for everything; soft reset clears the datapath, not the registers

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tpu_core is
    generic(
        bram_lat : integer := 1;--port b read latency of the buffers
        byte_addr : boolean := true
    );
    port(
        s_axi_lite_aclk : in std_logic;
        s_axi_lite_aresetn : in std_logic;
        s_axi_lite_awvalid : in std_logic;
        s_axi_lite_awready : out std_logic;
        s_axi_lite_awaddr : in std_logic_vector(6 downto 0);
        s_axi_lite_awprot : in std_logic_vector(2 downto 0);
        s_axi_lite_wvalid : in std_logic;
        s_axi_lite_wready : out std_logic;
        s_axi_lite_wdata : in std_logic_vector(31 downto 0);
        s_axi_lite_wstrb : in std_logic_vector(3 downto 0);
        s_axi_lite_bvalid : out std_logic;
        s_axi_lite_bready : in std_logic;
        s_axi_lite_bresp : out std_logic_vector(1 downto 0);
        s_axi_lite_arvalid : in std_logic;
        s_axi_lite_arready : out std_logic;
        s_axi_lite_araddr : in std_logic_vector(6 downto 0);
        s_axi_lite_arprot : in std_logic_vector(2 downto 0);
        s_axi_lite_rvalid : out std_logic;
        s_axi_lite_rready : in std_logic;
        s_axi_lite_rdata : out std_logic_vector(31 downto 0);
        s_axi_lite_rresp : out std_logic_vector(1 downto 0);

        bram_a_addr : out std_logic_vector(31 downto 0);
        bram_a_clk : out std_logic;
        bram_a_din : out std_logic_vector(63 downto 0);
        bram_a_dout : in std_logic_vector(63 downto 0);
        bram_a_en : out std_logic;
        bram_a_we : out std_logic_vector(7 downto 0);
        bram_a_rst : out std_logic;

        bram_w_addr : out std_logic_vector(31 downto 0);
        bram_w_clk : out std_logic;
        bram_w_din : out std_logic_vector(63 downto 0);
        bram_w_dout : in std_logic_vector(63 downto 0);
        bram_w_en : out std_logic;
        bram_w_we : out std_logic_vector(7 downto 0);
        bram_w_rst : out std_logic;

        bram_o_addr : out std_logic_vector(31 downto 0);
        bram_o_clk : out std_logic;
        bram_o_din : out std_logic_vector(63 downto 0);
        bram_o_dout : in std_logic_vector(63 downto 0);
        bram_o_en : out std_logic;
        bram_o_we : out std_logic_vector(7 downto 0);
        bram_o_rst : out std_logic;

        bram_p_addr : out std_logic_vector(31 downto 0);
        bram_p_clk : out std_logic;
        bram_p_din : out std_logic_vector(127 downto 0);
        bram_p_dout : in std_logic_vector(127 downto 0);
        bram_p_en : out std_logic;
        bram_p_we : out std_logic_vector(15 downto 0);
        bram_p_rst : out std_logic;

        done_irq : out std_logic--level: status.done
    );
end tpu_core;

architecture rtl of tpu_core is

    --vivado reads the interface attributes here, in the architecture, not in the entity
    --the attribute names stay uppercase to match lab 7's working module reference exactly
    attribute X_INTERFACE_INFO : string;
    attribute X_INTERFACE_MODE : string;
    attribute X_INTERFACE_PARAMETER : string;--declares port b's master as a bram controller, as blk_mem_gen expects
    attribute X_INTERFACE_INFO of bram_a_addr : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A ADDR";
    attribute X_INTERFACE_INFO of bram_a_clk : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A CLK";
    attribute X_INTERFACE_INFO of bram_a_din : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A DIN";
    attribute X_INTERFACE_INFO of bram_a_dout : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A DOUT";
    attribute X_INTERFACE_INFO of bram_a_en : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A EN";
    attribute X_INTERFACE_INFO of bram_a_we : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A WE";
    attribute X_INTERFACE_INFO of bram_a_rst : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_A RST";
    attribute X_INTERFACE_MODE of bram_a_addr : signal is "Master";
    attribute X_INTERFACE_PARAMETER of bram_a_addr : signal is "XIL_INTERFACENAME BRAM_A, MASTER_TYPE BRAM_CTRL, MEM_WIDTH 64, MEM_SIZE 131072, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE";
    attribute X_INTERFACE_INFO of bram_w_addr : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W ADDR";
    attribute X_INTERFACE_INFO of bram_w_clk : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W CLK";
    attribute X_INTERFACE_INFO of bram_w_din : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W DIN";
    attribute X_INTERFACE_INFO of bram_w_dout : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W DOUT";
    attribute X_INTERFACE_INFO of bram_w_en : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W EN";
    attribute X_INTERFACE_INFO of bram_w_we : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W WE";
    attribute X_INTERFACE_INFO of bram_w_rst : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_W RST";
    attribute X_INTERFACE_MODE of bram_w_addr : signal is "Master";
    attribute X_INTERFACE_PARAMETER of bram_w_addr : signal is "XIL_INTERFACENAME BRAM_W, MASTER_TYPE BRAM_CTRL, MEM_WIDTH 64, MEM_SIZE 131072, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE";
    attribute X_INTERFACE_INFO of bram_o_addr : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O ADDR";
    attribute X_INTERFACE_INFO of bram_o_clk : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O CLK";
    attribute X_INTERFACE_INFO of bram_o_din : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O DIN";
    attribute X_INTERFACE_INFO of bram_o_dout : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O DOUT";
    attribute X_INTERFACE_INFO of bram_o_en : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O EN";
    attribute X_INTERFACE_INFO of bram_o_we : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O WE";
    attribute X_INTERFACE_INFO of bram_o_rst : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_O RST";
    attribute X_INTERFACE_MODE of bram_o_addr : signal is "Master";
    attribute X_INTERFACE_PARAMETER of bram_o_addr : signal is "XIL_INTERFACENAME BRAM_O, MASTER_TYPE BRAM_CTRL, MEM_WIDTH 64, MEM_SIZE 131072, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE";
    attribute X_INTERFACE_INFO of bram_p_addr : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P ADDR";
    attribute X_INTERFACE_INFO of bram_p_clk : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P CLK";
    attribute X_INTERFACE_INFO of bram_p_din : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P DIN";
    attribute X_INTERFACE_INFO of bram_p_dout : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P DOUT";
    attribute X_INTERFACE_INFO of bram_p_en : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P EN";
    attribute X_INTERFACE_INFO of bram_p_we : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P WE";
    attribute X_INTERFACE_INFO of bram_p_rst : signal is "xilinx.com:interface:bram_rtl:1.0 BRAM_P RST";
    attribute X_INTERFACE_MODE of bram_p_addr : signal is "Master";
    attribute X_INTERFACE_PARAMETER of bram_p_addr : signal is "XIL_INTERFACENAME BRAM_P, MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 16384, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE";

    signal clk : std_logic;
    signal rstn : std_logic;
    signal core_rstn : std_logic := '0';--rstn and no soft reset, registered

    signal start : std_logic;
    signal soft_reset : std_logic;
    signal num_g : std_logic_vector(15 downto 0);
    signal num_k : std_logic_vector(11 downto 0);
    signal num_f : std_logic_vector(15 downto 0);
    signal a_base : std_logic_vector(13 downto 0);
    signal w_base : std_logic_vector(13 downto 0);
    signal o_base : std_logic_vector(13 downto 0);
    signal o_stride : std_logic_vector(13 downto 0);
    signal p_base : std_logic_vector(9 downto 0);
    signal out_zp : std_logic_vector(7 downto 0);
    signal act_min : std_logic_vector(7 downto 0);
    signal act_max : std_logic_vector(7 downto 0);
    signal dw_mode : std_logic;
    signal in_w : std_logic_vector(11 downto 0);
    signal in_h : std_logic_vector(11 downto 0);
    signal stride2 : std_logic;
    signal in_zp : std_logic_vector(7 downto 0);
    signal y0 : std_logic_vector(11 downto 0);
    signal out_y0 : std_logic_vector(11 downto 0);
    signal job_k : std_logic_vector(11 downto 0);--num_k, or 72 in depthwise mode

    signal busy : std_logic := '0';
    signal job_start : std_logic;
    signal job_done : std_logic := '0';
    signal job_err : std_logic := '0';
    signal any_err : std_logic;
    signal cycles : unsigned(31 downto 0) := (others => '0');
    signal tiles : unsigned(31 downto 0) := (others => '0');
    signal done_f : unsigned(15 downto 0) := (others => '0');
    signal done_g : unsigned(15 downto 0) := (others => '0');
    signal done_status : std_logic := '0';

    signal a_addr : std_logic_vector(13 downto 0);
    signal w_addr : std_logic_vector(13 downto 0);
    signal o_addr : std_logic_vector(13 downto 0);
    signal p_addr : std_logic_vector(9 downto 0);
    signal a_en : std_logic;
    signal w_en : std_logic;
    signal o_en : std_logic;
    signal o_we : std_logic;
    signal p_en : std_logic;
    signal o_din : std_logic_vector(63 downto 0);

    signal arr_in_valid : std_logic;
    signal arr_in_last : std_logic;
    signal arr_in_a : std_logic_vector(63 downto 0);
    signal arr_in_b : std_logic_vector(63 downto 0);
    signal arr_out_valid : std_logic;
    signal arr_out_last : std_logic;
    signal arr_out_row : std_logic_vector(2 downto 0);
    signal arr_out_data : std_logic_vector(8*32-1 downto 0);

    signal lane_bias : std_logic_vector(8*32-1 downto 0);
    signal lane_mult : std_logic_vector(8*32-1 downto 0);
    signal lane_rshift : std_logic_vector(8*5-1 downto 0);
    signal param_err : std_logic;

    signal rq_valid : std_logic_vector(7 downto 0);
    signal rq_last : std_logic_vector(7 downto 0);
    signal rq_data : std_logic_vector(63 downto 0);
    signal tile_done : std_logic;

    function to_bram_addr(word : std_logic_vector; shift : integer) return std_logic_vector is
        variable a : unsigned(31 downto 0);
    begin
        a := resize(unsigned(word), 32);
        if byte_addr then
            a := shift_left(a, shift);
        end if;
        return std_logic_vector(a);
    end function;

begin

    clk <= s_axi_lite_aclk;
    rstn <= s_axi_lite_aresetn;

    process(clk)
    begin
        if rising_edge(clk) then
            core_rstn <= rstn and not soft_reset;
        end if;
    end process;

    u_regs : entity work.tpu_regs
        generic map(addr_w => 7, rows => 8, cols => 8)
        port map(
            clk => clk,
            rstn => rstn,
            s_axi_awvalid => s_axi_lite_awvalid,
            s_axi_awready => s_axi_lite_awready,
            s_axi_awaddr => s_axi_lite_awaddr,
            s_axi_wvalid => s_axi_lite_wvalid,
            s_axi_wready => s_axi_lite_wready,
            s_axi_wdata => s_axi_lite_wdata,
            s_axi_bvalid => s_axi_lite_bvalid,
            s_axi_bready => s_axi_lite_bready,
            s_axi_bresp => s_axi_lite_bresp,
            s_axi_arvalid => s_axi_lite_arvalid,
            s_axi_arready => s_axi_lite_arready,
            s_axi_araddr => s_axi_lite_araddr,
            s_axi_rvalid => s_axi_lite_rvalid,
            s_axi_rready => s_axi_lite_rready,
            s_axi_rdata => s_axi_lite_rdata,
            s_axi_rresp => s_axi_lite_rresp,
            start => start,
            soft_reset => soft_reset,
            num_g => num_g,
            num_k => num_k,
            num_f => num_f,
            a_base => a_base,
            w_base => w_base,
            o_base => o_base,
            o_stride => o_stride,
            p_base => p_base,
            out_zp => out_zp,
            act_min => act_min,
            act_max => act_max,
            dw_mode => dw_mode,
            in_w => in_w,
            in_h => in_h,
            stride2 => stride2,
            in_zp => in_zp,
            y0 => y0,
            out_y0 => out_y0,
            busy => busy,
            done => job_done,
            err => any_err,
            cycles => std_logic_vector(cycles),
            tiles => std_logic_vector(tiles)
        );

    --a job starts on start when idle and the loop counts are valid (g, f >= 1, k >= 8)
    --a depthwise job always has k = 72 (8 channels x 9 taps) and needs in_w >= 1
    job_k <= std_logic_vector(to_unsigned(72, 12)) when dw_mode = '1' else num_k;
    job_start <= '1' when start = '1' and busy = '0' and unsigned(num_g) /= 0 and unsigned(num_f) /= 0
                          and unsigned(job_k) >= 8 and (dw_mode = '0' or unsigned(in_w) /= 0) else '0';
    any_err <= job_err or param_err;

    process(clk)
    begin
        if rising_edge(clk) then
            job_done <= '0';
            job_err <= '0';
            if core_rstn = '0' then
                busy <= '0';
                done_status <= '0';
            else
                if start = '1' then
                    done_status <= '0';
                    if job_start = '0' then
                        job_err <= '1';--start while busy, or bad g / f / k
                    end if;
                end if;
                if job_start = '1' then
                    busy <= '1';
                    cycles <= (others => '0');
                    tiles <= (others => '0');
                    done_f <= (others => '0');
                    done_g <= (others => '0');
                elsif busy = '1' then
                    cycles <= cycles+1;
                    if tile_done = '1' then
                        tiles <= tiles+1;
                        if done_f = unsigned(num_f)-1 then
                            done_f <= (others => '0');
                            if done_g = unsigned(num_g)-1 then
                                busy <= '0';
                                job_done <= '1';
                                done_status <= '1';
                            else
                                done_g <= done_g+1;
                            end if;
                        else
                            done_f <= done_f+1;
                        end if;
                    end if;
                end if;
            end if;
        end if;
    end process;

    done_irq <= done_status;

    u_seq : entity work.tile_sequencer
        generic map(addr_w => 14, bram_lat => bram_lat)
        port map(
            clk => clk,
            rstn => core_rstn,
            start => job_start,
            num_g => num_g,
            num_k => job_k,
            num_f => num_f,
            a_base => a_base,
            w_base => w_base,
            dw => dw_mode,
            in_w => in_w,
            in_h => in_h,
            stride2 => stride2,
            in_zp => in_zp,
            y0 => y0,
            out_y0 => out_y0,
            issuing => open,
            abuf_addr => a_addr,
            abuf_en => a_en,
            abuf_dout => bram_a_dout,
            wbuf_addr => w_addr,
            wbuf_en => w_en,
            wbuf_dout => bram_w_dout,
            arr_valid => arr_in_valid,
            arr_last => arr_in_last,
            arr_a => arr_in_a,
            arr_b => arr_in_b
        );

    u_array : entity work.systolic_array
        generic map(rows => 8, cols => 8, data_w => 8)
        port map(
            clk => clk,
            rstn => core_rstn,
            in_valid => arr_in_valid,
            in_last => arr_in_last,
            in_a => arr_in_a,
            in_b => arr_in_b,
            out_valid => arr_out_valid,
            out_last => arr_out_last,
            out_row => arr_out_row,
            out_data => arr_out_data
        );

    u_params : entity work.param_loader
        generic map(addr_w => 10, bram_lat => bram_lat)
        port map(
            clk => clk,
            rstn => core_rstn,
            start => job_start,
            num_f => num_f,
            p_base => p_base,
            pbuf_addr => p_addr,
            pbuf_en => p_en,
            pbuf_dout => bram_p_dout,
            row_valid => arr_out_valid,
            row_last => arr_out_last,
            lane_bias => lane_bias,
            lane_mult => lane_mult,
            lane_rshift => lane_rshift,
            err => param_err
        );

    gen_requant : for j in 0 to 7 generate
        u_rq : entity work.requant
            port map(
                clk => clk,
                rstn => core_rstn,
                in_valid => arr_out_valid,
                in_last => arr_out_last,
                in_acc => arr_out_data((j+1)*32-1 downto j*32),
                in_bias => lane_bias((j+1)*32-1 downto j*32),
                in_mult => lane_mult((j+1)*32-1 downto j*32),
                in_rshift => lane_rshift((j+1)*5-1 downto j*5),
                in_zp => out_zp,
                in_min => act_min,
                in_max => act_max,
                out_valid => rq_valid(j),
                out_last => rq_last(j),
                out_data => rq_data((j+1)*8-1 downto j*8)
            );
    end generate;

    u_transpose : entity work.out_transpose
        generic map(addr_w => 14)
        port map(
            clk => clk,
            rstn => core_rstn,
            start => job_start,
            num_f => num_f,
            o_base => o_base,
            o_stride => o_stride,
            in_valid => rq_valid(0),--all lanes move together
            in_last => rq_last(0),
            in_data => rq_data,
            obuf_addr => o_addr,
            obuf_en => o_en,
            obuf_we => o_we,
            obuf_din => o_din,
            tile_done => tile_done
        );

    bram_a_addr <= to_bram_addr(a_addr, 3);
    bram_a_clk <= clk;
    bram_a_din <= (others => '0');
    bram_a_en <= a_en;
    bram_a_we <= (others => '0');
    bram_a_rst <= '0';

    bram_w_addr <= to_bram_addr(w_addr, 3);
    bram_w_clk <= clk;
    bram_w_din <= (others => '0');
    bram_w_en <= w_en;
    bram_w_we <= (others => '0');
    bram_w_rst <= '0';

    bram_o_addr <= to_bram_addr(o_addr, 3);
    bram_o_clk <= clk;
    bram_o_din <= o_din;
    bram_o_en <= o_en;
    bram_o_we <= (others => o_we);
    bram_o_rst <= '0';

    bram_p_addr <= to_bram_addr(p_addr, 4);
    bram_p_clk <= clk;
    bram_p_din <= (others => '0');
    bram_p_en <= p_en;
    bram_p_we <= (others => '0');
    bram_p_rst <= '0';

end architecture rtl;
