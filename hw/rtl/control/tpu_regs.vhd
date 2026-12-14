--axi-lite register file of the tpu (register map v2, docs/architecture/tpu_architecture.md section 7)
--handshake follows lab 7 conv_config.vhd (easyaxil): one write or read in flight, 32-bit accesses only
--0x00 ctrl     w   [0] start (one-clock pulse), [1] soft_reset (one-clock pulse)
--0x04 status   r/w [0] busy, [1] done (sticky, write 1 to clear, cleared by start), [2] error (sticky, w1c)
--0x08 version  r   0x00020000
--0x0c config   r   [7:0] rows, [15:8] cols
--0x10 num_g    rw  pixel groups per job (g >= 1)
--0x14 num_k    rw  beats per tile (8 <= k <= 4095), ignored in depthwise mode (k = 72)
--0x18 num_f    rw  filter groups per job (f >= 1)
--0x1c a_base   rw  a_buf word address
--0x20 w_base   rw  w_buf word address
--0x24 o_base   rw  o_buf word address
--0x28 o_stride rw  output words per pixel group
--0x2c p_base   rw  first p_buf entry
--0x30 qparam   rw  [7:0] out_zp, [15:8] act_min, [23:16] act_max (signed)
--0x34 cycles   r   clocks of the last (or running) job
--0x38 tiles    r   tiles written by the last (or running) job
--depthwise 3x3 jobs (section 13): num_f = channels/8, num_g = output rows * output groups per row
--0x3c mode     rw  [0] 0 = 1x1 / im2col, 1 = depthwise 3x3
--0x40 in_w     rw  input image width in pixels
--0x44 in_h     rw  input image height in pixels
--0x48 stride   rw  1 (padding 1 on every side) or 2 (padding on the bottom and right only)
--0x4c in_zp    rw  [7:0] value of a pixel outside the image (signed)
--0x50 y0       rw  image row held at a_base (first row of the band in a_buf)
--0x54 out_y0   rw  first output row of the job

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tpu_regs is
    generic(
        addr_w : integer := 7;--byte address bits seen by the register file (32 registers)
        rows : integer := 8;
        cols : integer := 8
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;

        s_axi_awvalid : in std_logic;
        s_axi_awready : out std_logic;
        s_axi_awaddr : in std_logic_vector(addr_w-1 downto 0);
        s_axi_wvalid : in std_logic;
        s_axi_wready : out std_logic;
        s_axi_wdata : in std_logic_vector(31 downto 0);
        s_axi_bvalid : out std_logic;
        s_axi_bready : in std_logic;
        s_axi_bresp : out std_logic_vector(1 downto 0);
        s_axi_arvalid : in std_logic;
        s_axi_arready : out std_logic;
        s_axi_araddr : in std_logic_vector(addr_w-1 downto 0);
        s_axi_rvalid : out std_logic;
        s_axi_rready : in std_logic;
        s_axi_rdata : out std_logic_vector(31 downto 0);
        s_axi_rresp : out std_logic_vector(1 downto 0);

        start : out std_logic;--one-clock pulse
        soft_reset : out std_logic;--one-clock pulse
        num_g : out std_logic_vector(15 downto 0);
        num_k : out std_logic_vector(11 downto 0);
        num_f : out std_logic_vector(15 downto 0);
        a_base : out std_logic_vector(13 downto 0);
        w_base : out std_logic_vector(13 downto 0);
        o_base : out std_logic_vector(13 downto 0);
        o_stride : out std_logic_vector(13 downto 0);
        p_base : out std_logic_vector(9 downto 0);
        out_zp : out std_logic_vector(7 downto 0);
        act_min : out std_logic_vector(7 downto 0);
        act_max : out std_logic_vector(7 downto 0);
        dw_mode : out std_logic;
        in_w : out std_logic_vector(11 downto 0);
        in_h : out std_logic_vector(11 downto 0);
        stride2 : out std_logic;
        in_zp : out std_logic_vector(7 downto 0);
        y0 : out std_logic_vector(11 downto 0);
        out_y0 : out std_logic_vector(11 downto 0);

        busy : in std_logic;
        done : in std_logic;--one-clock pulse when a job finishes
        err : in std_logic;--one-clock pulse on an internal error
        cycles : in std_logic_vector(31 downto 0);
        tiles : in std_logic_vector(31 downto 0)
    );
end tpu_regs;

architecture rtl of tpu_regs is

    constant version : std_logic_vector(31 downto 0) := x"00020000";

    signal wr_ready : std_logic := '0';
    signal wr_resp : std_logic := '0';
    signal rd_valid : std_logic := '0';
    signal rd_ready : std_logic;
    signal rd_data : std_logic_vector(31 downto 0) := (others => '0');
    signal wr_index : std_logic_vector(addr_w-3 downto 0);
    signal rd_index : std_logic_vector(addr_w-3 downto 0);

    signal r_start : std_logic := '0';
    signal r_soft_reset : std_logic := '0';
    signal r_done : std_logic := '0';
    signal r_error : std_logic := '0';
    signal r_num_g : std_logic_vector(31 downto 0) := (others => '0');
    signal r_num_k : std_logic_vector(31 downto 0) := (others => '0');
    signal r_num_f : std_logic_vector(31 downto 0) := (others => '0');
    signal r_a_base : std_logic_vector(31 downto 0) := (others => '0');
    signal r_w_base : std_logic_vector(31 downto 0) := (others => '0');
    signal r_o_base : std_logic_vector(31 downto 0) := (others => '0');
    signal r_o_stride : std_logic_vector(31 downto 0) := (others => '0');
    signal r_p_base : std_logic_vector(31 downto 0) := (others => '0');
    signal r_qparam : std_logic_vector(31 downto 0) := (others => '0');
    signal r_mode : std_logic_vector(31 downto 0) := (others => '0');
    signal r_in_w : std_logic_vector(31 downto 0) := (others => '0');
    signal r_in_h : std_logic_vector(31 downto 0) := (others => '0');
    signal r_stride : std_logic_vector(31 downto 0) := (others => '0');
    signal r_in_zp : std_logic_vector(31 downto 0) := (others => '0');
    signal r_y0 : std_logic_vector(31 downto 0) := (others => '0');
    signal r_out_y0 : std_logic_vector(31 downto 0) := (others => '0');

begin

    wr_index <= s_axi_awaddr(addr_w-1 downto 2);
    rd_index <= s_axi_araddr(addr_w-1 downto 2);

    process(clk)
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                wr_ready <= '0';
                wr_resp <= '0';
            else
                wr_ready <= not wr_ready and s_axi_awvalid and s_axi_wvalid and (not wr_resp or s_axi_bready);
                wr_resp <= wr_ready or (not s_axi_bready and wr_resp);
            end if;
        end if;
    end process;

    s_axi_awready <= wr_ready;
    s_axi_wready <= wr_ready;
    s_axi_bvalid <= wr_resp;
    s_axi_bresp <= "00";

    rd_ready <= s_axi_arvalid and not rd_valid;
    s_axi_arready <= not rd_valid;

    process(clk)
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                rd_valid <= '0';
            else
                rd_valid <= rd_ready or (not s_axi_rready and rd_valid);
            end if;
        end if;
    end process;

    s_axi_rvalid <= rd_valid;
    s_axi_rdata <= rd_data;
    s_axi_rresp <= "00";

    process(clk)
    begin
        if rising_edge(clk) then
            r_start <= '0';
            r_soft_reset <= '0';
            if rstn = '0' then
                r_done <= '0';
                r_error <= '0';
                r_num_g <= (others => '0');
                r_num_k <= (others => '0');
                r_num_f <= (others => '0');
                r_a_base <= (others => '0');
                r_w_base <= (others => '0');
                r_o_base <= (others => '0');
                r_o_stride <= (others => '0');
                r_p_base <= (others => '0');
                r_qparam <= (others => '0');
                r_mode <= (others => '0');
                r_in_w <= (others => '0');
                r_in_h <= (others => '0');
                r_stride <= (others => '0');
                r_in_zp <= (others => '0');
                r_y0 <= (others => '0');
                r_out_y0 <= (others => '0');
            else
                if wr_ready = '1' then
                    case to_integer(unsigned(wr_index)) is
                        when 0 =>
                            r_start <= s_axi_wdata(0);
                            r_soft_reset <= s_axi_wdata(1);
                            if s_axi_wdata(0) = '1' then
                                r_done <= '0';
                            end if;
                        when 1 =>
                            if s_axi_wdata(1) = '1' then
                                r_done <= '0';
                            end if;
                            if s_axi_wdata(2) = '1' then
                                r_error <= '0';
                            end if;
                        when 4 => r_num_g <= s_axi_wdata;
                        when 5 => r_num_k <= s_axi_wdata;
                        when 6 => r_num_f <= s_axi_wdata;
                        when 7 => r_a_base <= s_axi_wdata;
                        when 8 => r_w_base <= s_axi_wdata;
                        when 9 => r_o_base <= s_axi_wdata;
                        when 10 => r_o_stride <= s_axi_wdata;
                        when 11 => r_p_base <= s_axi_wdata;
                        when 12 => r_qparam <= s_axi_wdata;
                        when 15 => r_mode <= s_axi_wdata;
                        when 16 => r_in_w <= s_axi_wdata;
                        when 17 => r_in_h <= s_axi_wdata;
                        when 18 => r_stride <= s_axi_wdata;
                        when 19 => r_in_zp <= s_axi_wdata;
                        when 20 => r_y0 <= s_axi_wdata;
                        when 21 => r_out_y0 <= s_axi_wdata;
                        when others => null;
                    end case;
                end if;
                if done = '1' then--a finishing job wins over a clear in the same clock
                    r_done <= '1';
                end if;
                if err = '1' then
                    r_error <= '1';
                end if;
            end if;
        end if;
    end process;

    process(clk)
    begin
        if rising_edge(clk) then
            if rd_ready = '1' then
                rd_data <= (others => '0');
                case to_integer(unsigned(rd_index)) is
                    when 1 =>
                        rd_data(0) <= busy;
                        rd_data(1) <= r_done;
                        rd_data(2) <= r_error;
                    when 2 => rd_data <= version;
                    when 3 =>
                        rd_data(7 downto 0) <= std_logic_vector(to_unsigned(rows, 8));
                        rd_data(15 downto 8) <= std_logic_vector(to_unsigned(cols, 8));
                    when 4 => rd_data <= r_num_g;
                    when 5 => rd_data <= r_num_k;
                    when 6 => rd_data <= r_num_f;
                    when 7 => rd_data <= r_a_base;
                    when 8 => rd_data <= r_w_base;
                    when 9 => rd_data <= r_o_base;
                    when 10 => rd_data <= r_o_stride;
                    when 11 => rd_data <= r_p_base;
                    when 12 => rd_data <= r_qparam;
                    when 13 => rd_data <= cycles;
                    when 14 => rd_data <= tiles;
                    when 15 => rd_data <= r_mode;
                    when 16 => rd_data <= r_in_w;
                    when 17 => rd_data <= r_in_h;
                    when 18 => rd_data <= r_stride;
                    when 19 => rd_data <= r_in_zp;
                    when 20 => rd_data <= r_y0;
                    when 21 => rd_data <= r_out_y0;
                    when others => null;
                end case;
            end if;
        end if;
    end process;

    start <= r_start;
    soft_reset <= r_soft_reset;
    num_g <= r_num_g(15 downto 0);
    num_k <= r_num_k(11 downto 0);
    num_f <= r_num_f(15 downto 0);
    a_base <= r_a_base(13 downto 0);
    w_base <= r_w_base(13 downto 0);
    o_base <= r_o_base(13 downto 0);
    o_stride <= r_o_stride(13 downto 0);
    p_base <= r_p_base(9 downto 0);
    out_zp <= r_qparam(7 downto 0);
    act_min <= r_qparam(15 downto 8);
    act_max <= r_qparam(23 downto 16);
    dw_mode <= r_mode(0);
    in_w <= r_in_w(11 downto 0);
    in_h <= r_in_h(11 downto 0);
    stride2 <= r_stride(1);
    in_zp <= r_in_zp(7 downto 0);
    y0 <= r_y0(11 downto 0);
    out_y0 <= r_out_y0(11 downto 0);

end architecture rtl;
