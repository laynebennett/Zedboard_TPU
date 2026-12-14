--runs one job: for g in 0..g-1, for f in 0..f-1, for k in 0..k-1 it reads
--a_buf[a_base + g*k + k] and w_buf[w_base + f*k + k] and hands them to the array as one beat
--tiles follow each other with no gap, in_last marks beat k-1 of every tile
--addresses are kept as running pointers, so there are no multipliers in the loops
--the bram read latency (bram_lat clocks) is matched by delaying valid and last
--a start while a job is still being issued is ignored
--depthwise mode (dw = '1', docs/architecture/tpu_architecture.md section 13): k must be 72;
--g walks the output groups row by row (out_wg groups per output row, starting at row out_y0),
--f the channel groups, and the a reads change to 3 words of one input row per (channel c, tap
--row dy), in the order c, dy, word:
--a_buf[a_base + ((s*yo + dy - pad - y0)*in_wg + xw0 + word)*8*num_f + 8*f + c]
--xw0 = xw - 1 for stride 1 (pad 1), 2*xw for stride 2 (pad 0)
--window_fetch turns each 3 words into the 3 beats dx = 0, 1, 2 and masks pixels outside the
--image with in_zp; it adds wf_lat clocks, so w, valid and last are delayed by that much more
--a depthwise job spends 3 clocks before its first read working out the row stride and the
--first address (two multiplies, once per job)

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
        dw : in std_logic;--'1' = depthwise 3x3
        in_w : in std_logic_vector(11 downto 0);
        in_h : in std_logic_vector(11 downto 0);
        stride2 : in std_logic;
        in_zp : in std_logic_vector(7 downto 0);
        y0 : in std_logic_vector(11 downto 0);
        out_y0 : in std_logic_vector(11 downto 0);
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

    constant wf_lat : integer := 4;--window_fetch: third word of a window to beat dx = 0, plus 2
    constant pipe_n : integer := bram_lat+wf_lat;

    signal run : std_logic := '0';
    signal prep : unsigned(1 downto 0) := (others => '0');--depthwise setup steps left
    signal k : unsigned(11 downto 0) := (others => '0');
    signal f : unsigned(15 downto 0) := (others => '0');
    signal g : unsigned(15 downto 0) := (others => '0');
    signal a_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--address of this clock's a read
    signal a_tile : unsigned(addr_w-1 downto 0) := (others => '0');--first a address of the current tile
    signal w_ptr : unsigned(addr_w-1 downto 0) := (others => '0');

    --depthwise job constants, set up after start
    signal dw_r : std_logic := '0';
    signal s2 : std_logic := '0';
    signal chans : unsigned(addr_w-1 downto 0) := (others => '0');--8*num_f
    signal in_wg : unsigned(8 downto 0) := (others => '0');--words per input row
    signal out_wg : unsigned(8 downto 0) := (others => '0');--groups per output row
    signal row_stride : unsigned(addr_w-1 downto 0) := (others => '0');--in_wg*chans
    signal row0 : unsigned(addr_w-1 downto 0) := (others => '0');--s*out_y0 - pad - y0 (mod 2^addr_w)

    --depthwise loop state
    signal wd : unsigned(1 downto 0) := (others => '0');--word of the window, 0 .. 2
    signal dy : unsigned(1 downto 0) := (others => '0');
    signal xw : unsigned(8 downto 0) := (others => '0');--output group within the row
    signal c_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--word 0, dy 0 of this channel
    signal r_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--word 0 of this channel and dy
    signal g_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--f = 0 of this output group
    signal y_ptr : unsigned(addr_w-1 downto 0) := (others => '0');--f = 0, xw = 0 of this output row
    signal y_g : signed(13 downto 0) := (others => '0');--input row of dy = 0: s*yo - pad
    signal x_g : signed(12 downto 0) := (others => '0');--input x of lane 0, dx = 0: 8*s*xw - pad
    signal row_ok : std_logic;

    type tag_pipe_t is array (1 to bram_lat) of std_logic_vector(15 downto 0);
    signal tag_pipe : tag_pipe_t := (others => (others => '0'));--word index, row ok, x of lane 0
    type word_pipe_t is array (1 to wf_lat) of std_logic_vector(63 downto 0);
    signal b_pipe : word_pipe_t := (others => (others => '0'));

    signal v_pipe : std_logic_vector(1 to pipe_n) := (others => '0');--index n: read issued n clocks ago
    signal l_pipe : std_logic_vector(1 to pipe_n) := (others => '0');
    signal wf_a : std_logic_vector(63 downto 0);
    signal pad : std_logic;

begin

    pad <= not s2;
    row_ok <= '1' when y_g+signed(resize(dy, 14)) >= 0
                       and y_g+signed(resize(dy, 14)) < signed(resize(unsigned(in_h), 14)) else '0';

    process(clk)
        variable nxt : unsigned(addr_w-1 downto 0);
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                run <= '0';
                prep <= (others => '0');
                v_pipe <= (others => '0');
                l_pipe <= (others => '0');
            else
                v_pipe(1) <= run;
                l_pipe(1) <= '0';
                for n in 2 to pipe_n loop
                    v_pipe(n) <= v_pipe(n-1);
                    l_pipe(n) <= l_pipe(n-1);
                end loop;

                tag_pipe(1) <= std_logic_vector(wd) & row_ok & std_logic_vector(x_g);
                for n in 2 to bram_lat loop
                    tag_pipe(n) <= tag_pipe(n-1);
                end loop;
                b_pipe(1) <= wbuf_dout;
                for n in 2 to wf_lat loop
                    b_pipe(n) <= b_pipe(n-1);
                end loop;

                if prep /= 0 then--depthwise setup, one step per clock
                    prep <= prep-1;
                    if prep = 3 then
                        row_stride <= resize(in_wg*chans, addr_w);
                    elsif prep = 2 then
                        a_ptr <= resize(unsigned(a_base)+row0*row_stride, addr_w);
                        if s2 = '0' then
                            a_ptr <= resize(unsigned(a_base)+row0*row_stride-chans, addr_w);
                        end if;
                    else
                        run <= '1';
                        a_tile <= a_ptr;
                        c_ptr <= a_ptr;
                        r_ptr <= a_ptr;
                        g_ptr <= a_ptr;
                        y_ptr <= a_ptr;
                    end if;
                elsif run = '0' then
                    if start = '1' and unsigned(num_g) /= 0 and unsigned(num_f) /= 0 and unsigned(num_k) /= 0 then
                        k <= (others => '0');
                        f <= (others => '0');
                        g <= (others => '0');
                        a_ptr <= unsigned(a_base);
                        a_tile <= unsigned(a_base);
                        w_ptr <= unsigned(w_base);
                        dw_r <= dw;
                        s2 <= stride2;
                        wd <= (others => '0');
                        dy <= (others => '0');
                        xw <= (others => '0');
                        chans <= resize(unsigned(num_f)&"000", addr_w);
                        in_wg <= resize(shift_right(unsigned(in_w)+7, 3), 9);
                        if stride2 = '1' then
                            out_wg <= resize(shift_right(shift_right(unsigned(in_w)+1, 1)+7, 3), 9);
                            y_g <= signed(resize(unsigned(out_y0)&'0', 14));
                            x_g <= (others => '0');
                            row0 <= resize(unsigned(out_y0)&'0', addr_w)-resize(unsigned(y0), addr_w);
                        else
                            out_wg <= resize(shift_right(unsigned(in_w)+7, 3), 9);
                            y_g <= signed(resize(unsigned(out_y0), 14))-1;
                            x_g <= to_signed(-1, 13);
                            row0 <= resize(unsigned(out_y0), addr_w)-1-resize(unsigned(y0), addr_w);
                        end if;
                        if dw = '1' then
                            prep <= "11";
                        else
                            run <= '1';
                        end if;
                    end if;
                elsif dw_r = '0' then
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
                else--depthwise
                    wd <= (others => '0');
                    dy <= (others => '0');
                    if k = unsigned(num_k)-1 then--last read of the tile
                        l_pipe(1) <= '1';
                        k <= (others => '0');
                        if f = unsigned(num_f)-1 then--next output group: channels start over
                            f <= (others => '0');
                            w_ptr <= unsigned(w_base);
                            if xw = out_wg-1 then--next output row
                                xw <= (others => '0');
                                if s2 = '1' then
                                    nxt := y_ptr+row_stride+row_stride;
                                    y_g <= y_g+2;
                                    x_g <= (others => '0');
                                else
                                    nxt := y_ptr+row_stride;
                                    y_g <= y_g+1;
                                    x_g <= to_signed(-1, 13);
                                end if;
                                y_ptr <= nxt;
                            else
                                xw <= xw+1;
                                if s2 = '1' then
                                    nxt := g_ptr+chans+chans;
                                    x_g <= x_g+16;
                                else
                                    nxt := g_ptr+chans;
                                    x_g <= x_g+8;
                                end if;
                            end if;
                            g_ptr <= nxt;
                            if g = unsigned(num_g)-1 then
                                run <= '0';
                            else
                                g <= g+1;
                            end if;
                        else--next channel group of the same output group
                            f <= f+1;
                            nxt := a_tile+8;
                            w_ptr <= w_ptr+1;
                        end if;
                        a_tile <= nxt;
                        c_ptr <= nxt;
                        r_ptr <= nxt;
                        a_ptr <= nxt;
                    else
                        k <= k+1;
                        w_ptr <= w_ptr+1;
                        if wd /= 2 then--next word of the window
                            wd <= wd+1;
                            dy <= dy;
                            a_ptr <= a_ptr+chans;
                        elsif dy /= 2 then--next tap row
                            dy <= dy+1;
                            r_ptr <= r_ptr+row_stride;
                            a_ptr <= r_ptr+row_stride;
                        else--next channel
                            c_ptr <= c_ptr+1;
                            r_ptr <= c_ptr+1;
                            a_ptr <= c_ptr+1;
                        end if;
                    end if;
                end if;
            end if;
        end if;
    end process;

    u_window : entity work.window_fetch
        port map(
            clk => clk,
            rstn => rstn,
            stride2 => s2,
            pad => pad,
            in_w => in_w,
            in_zp => in_zp,
            rd_valid => v_pipe(bram_lat),
            rd_idx => tag_pipe(bram_lat)(15 downto 14),
            rd_row_ok => tag_pipe(bram_lat)(13),
            rd_xbase => tag_pipe(bram_lat)(12 downto 0),
            rd_word => abuf_dout,
            out_a => wf_a
        );

    issuing <= run;
    abuf_addr <= std_logic_vector(a_ptr);
    wbuf_addr <= std_logic_vector(w_ptr);
    abuf_en <= run;
    wbuf_en <= run;

    arr_valid <= v_pipe(pipe_n) when dw_r = '1' else v_pipe(bram_lat);
    arr_last <= l_pipe(pipe_n) when dw_r = '1' else l_pipe(bram_lat);
    arr_a <= wf_a when dw_r = '1' else abuf_dout;
    arr_b <= b_pipe(wf_lat) when dw_r = '1' else wbuf_dout;

end architecture rtl;
