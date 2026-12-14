--depthwise window fetch (docs/architecture/tpu_architecture.md section 13.5)
--the tile sequencer reads 3 consecutive a_buf words of one input row per (channel, tap row);
--they arrive here as rd_idx = 0, 1, 2 and form a 24-byte window (word 0 = bytes 0..7)
--on the third word the window and its row tags are copied into a hold register, and the next
--3 clocks send the beats for dx = 0, 1, 2:
--lane i = window[s*i + dx + 7*pad], or in_zp when its input pixel x = xbase + s*i + dx is
--outside 0 .. in_w-1 or the row is outside the image (rd_row_ok = 0)
--xbase = s*8*xw - pad is the input x of lane 0 at dx = 0
--out_a is registered: beat dx of a window appears 2 + dx clocks after its third word arrives
--words keep arriving 1 per clock, so the next window fills while this one is sent

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity window_fetch is
    port(
        clk : in std_logic;
        rstn : in std_logic;

        stride2 : in std_logic;--'1' = stride 2
        pad : in std_logic;--'1' = 1 pixel of padding on the left and top
        in_w : in std_logic_vector(11 downto 0);--input image width in pixels
        in_zp : in std_logic_vector(7 downto 0);--value of a pixel outside the image

        rd_valid : in std_logic;--rd_word holds a window word this clock
        rd_idx : in std_logic_vector(1 downto 0);--which word of the window, 0 .. 2
        rd_row_ok : in std_logic;--the window's input row is inside the image
        rd_xbase : in std_logic_vector(12 downto 0);--signed input x of lane 0 at dx = 0
        rd_word : in std_logic_vector(63 downto 0);

        out_a : out std_logic_vector(63 downto 0)
    );
end window_fetch;

architecture rtl of window_fetch is

    signal w0 : std_logic_vector(63 downto 0) := (others => '0');
    signal w1 : std_logic_vector(63 downto 0) := (others => '0');
    signal hold : std_logic_vector(191 downto 0) := (others => '0');--byte n = window byte n
    signal h_ok : std_logic := '0';
    signal h_xbase : signed(12 downto 0) := (others => '0');
    signal dx : unsigned(1 downto 0) := (others => '0');
    signal a_reg : std_logic_vector(63 downto 0) := (others => '0');

begin

    process(clk)
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                dx <= "11";
                h_ok <= '0';
            else
                if rd_valid = '1' and rd_idx = "00" then
                    w0 <= rd_word;
                end if;
                if rd_valid = '1' and rd_idx = "01" then
                    w1 <= rd_word;
                end if;
                if rd_valid = '1' and rd_idx = "10" then
                    hold <= rd_word & w1 & w0;
                    h_ok <= rd_row_ok;
                    h_xbase <= signed(rd_xbase);
                    dx <= "00";
                elsif dx /= "11" then
                    dx <= dx+1;
                end if;
            end if;
        end if;
    end process;

    process(clk)
        variable sel : integer range 0 to 31;
        variable x : signed(13 downto 0);
    begin
        if rising_edge(clk) then
            for i in 0 to 7 loop
                if stride2 = '1' then
                    sel := 2*i+to_integer(dx);
                    x := resize(h_xbase, 14)+to_signed(2*i, 14)+signed(resize(dx, 14));
                else
                    sel := i+to_integer(dx);
                    x := resize(h_xbase, 14)+to_signed(i, 14)+signed(resize(dx, 14));
                end if;
                if pad = '1' then
                    sel := sel+7;
                end if;
                if h_ok = '1' and x >= 0 and x < signed(resize(unsigned(in_w), 14)) and sel <= 23 then
                    a_reg(8*i+7 downto 8*i) <= hold(8*sel+7 downto 8*sel);
                else
                    a_reg(8*i+7 downto 8*i) <= in_zp;
                end if;
            end loop;
        end if;
    end process;

    out_a <= a_reg;

end architecture rtl;
