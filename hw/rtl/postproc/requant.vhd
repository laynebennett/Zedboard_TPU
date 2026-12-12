--per-channel int32 -> int8 requantization, bit-exact with tflite's int8 conv kernels:
--y = clamp(multiplybyquantizedmultiplier(acc + bias, mult, -rshift) + zp, act_min, act_max)
--acc is the raw array sum of w*x, bias is the folded bias (b + in_off*sum(w)) exported by export_tflite.py
--multiplybyquantizedmultiplier = roundingdividebypot(saturatingroundingdoublinghighmul(x, mult), rshift)
--only right shifts are supported: every mobilenet v1/v2 layer has shift in -21..-1
--one value per clock, latency = 11 clocks, no back-pressure (same as the array)
--every parameter travels with its value, so channels and layers can change on any clock

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity requant is
    port(
        clk : in std_logic;
        rstn : in std_logic;--active-low synchronous reset

        in_valid : in std_logic;
        in_last : in std_logic;--passed through untouched
        in_acc : in std_logic_vector(31 downto 0);--signed array result
        in_bias : in std_logic_vector(31 downto 0);--signed folded bias of this channel
        in_mult : in std_logic_vector(31 downto 0);--signed quantized multiplier of this channel, in [2^30, 2^31)
        in_rshift : in std_logic_vector(4 downto 0);--right shift of this channel (= -tflite shift)
        in_zp : in std_logic_vector(7 downto 0);--signed output zero point
        in_min : in std_logic_vector(7 downto 0);--signed activation clamp low
        in_max : in std_logic_vector(7 downto 0);--signed activation clamp high

        out_valid : out std_logic;
        out_last : out std_logic;
        out_data : out std_logic_vector(7 downto 0)--signed int8 result
    );
end requant;

architecture rtl of requant is

    constant lat : integer := 11;
    constant int32_min : signed(31 downto 0) := x"80000000";
    constant int32_max : signed(31 downto 0) := x"7fffffff";

    type flag_pipe is array (1 to lat) of std_logic;
    signal v : flag_pipe;--valid for each stage
    signal l : flag_pipe;--last for each stage

    type s32_pipe is array (natural range <>) of signed(31 downto 0);
    type u5_pipe is array (natural range <>) of unsigned(4 downto 0);
    type s8_pipe is array (natural range <>) of signed(7 downto 0);

    signal mult : s32_pipe(1 to 2) := (others => (others => '0'));--used to compute stage 3
    --index k holds the parameter of the value now in stage k; stage n is computed from stage n-1
    signal rsh : u5_pipe(1 to 7) := (others => (others => '0'));--used to compute stage 8
    signal zp : s8_pipe(1 to 9) := (others => (others => '0'));--used to compute stage 10
    signal amin : s8_pipe(1 to 10) := (others => (others => '0'));--used to compute stage 11
    signal amax : s8_pipe(1 to 10) := (others => (others => '0'));
    signal ovf : std_logic_vector(3 to 6) := (others => '0');--x = mult = int32 min, the one saturating case of the high mul

    signal acc1 : signed(31 downto 0) := (others => '0');--stage 1: input registers
    signal bias1 : signed(31 downto 0) := (others => '0');
    signal x2 : signed(31 downto 0) := (others => '0');--stage 2: x = acc + bias
    signal p3 : signed(63 downto 0) := (others => '0');--stages 3-5: x*mult, extra registers let vivado pipeline the dsp cascade
    signal p4 : signed(63 downto 0) := (others => '0');
    signal p5 : signed(63 downto 0) := (others => '0');
    signal s6 : signed(63 downto 0) := (others => '0');--stage 6: product + rounding nudge
    signal q7 : signed(31 downto 0) := (others => '0');--stage 7: high mul result, (s6 / 2^31) truncated toward zero
    signal sh8 : signed(31 downto 0) := (others => '0');--stage 8: q7 >> rshift (arithmetic)
    signal up8 : std_logic := '0';--stage 8: remainder is past the rounding threshold
    signal r9 : signed(31 downto 0) := (others => '0');--stage 9: rounded quotient
    signal y10 : signed(32 downto 0) := (others => '0');--stage 10: + zero point, 33 bits so it cannot wrap
    signal o11 : signed(7 downto 0) := (others => '0');--stage 11: clamped int8

begin

    out_valid <= v(lat);
    out_last <= l(lat);
    out_data <= std_logic_vector(o11);

    process(clk) is
        variable mask : unsigned(31 downto 0);
        variable thr : unsigned(31 downto 0);
        variable rem_v : unsigned(31 downto 0);
        variable t : signed(63 downto 0);
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                v <= (others => '0');
                l <= (others => '0');
            else
                v <= in_valid & v(1 to lat-1);
                l <= in_last & l(1 to lat-1);
            end if;

            --parameters ride along until the stage that uses them
            mult(1) <= signed(in_mult);
            mult(2) <= mult(1);
            rsh(1) <= unsigned(in_rshift);
            rsh(2 to 7) <= rsh(1 to 6);
            zp(1) <= signed(in_zp);
            zp(2 to 9) <= zp(1 to 8);
            amin(1) <= signed(in_min);
            amin(2 to 10) <= amin(1 to 9);
            amax(1) <= signed(in_max);
            amax(2 to 10) <= amax(1 to 9);

            acc1 <= signed(in_acc);--stage 1
            bias1 <= signed(in_bias);

            x2 <= acc1 + bias1;--stage 2: wraps like c int32, the true conv sum always fits

            p3 <= x2 * mult(2);--stage 3
            if x2 = int32_min and mult(2) = int32_min then
                ovf(3) <= '1';
            else
                ovf(3) <= '0';
            end if;
            p4 <= p3;--stage 4
            p5 <= p4;--stage 5
            ovf(4 to 6) <= ovf(3 to 5);

            if p5 >= 0 then--stage 6: nudge = 2^30 for ab >= 0, 1 - 2^30 otherwise
                s6 <= p5 + to_signed(2**30, 64);
            else
                s6 <= p5 + to_signed(1 - 2**30, 64);
            end if;

            if s6 < 0 then--stage 7: c division truncates toward zero, so round negative values up
                t := s6 + to_signed(2**30, 64) + to_signed(2**30 - 1, 64);
            else
                t := s6;
            end if;
            if ovf(6) = '1' then
                q7 <= int32_max;
            else
                q7 <= resize(shift_right(t, 31), 32);
            end if;

            --stage 8: roundingdividebypot, mask = 2^e - 1, threshold = mask/2 + (x < 0)
            mask := shift_right(unsigned'(x"ffffffff"), 32 - to_integer(rsh(7)));
            rem_v := unsigned(q7) and mask;
            thr := shift_right(mask, 1);
            if q7 < 0 then
                thr := thr + 1;
            end if;
            sh8 <= shift_right(q7, to_integer(rsh(7)));
            if rem_v > thr then
                up8 <= '1';
            else
                up8 <= '0';
            end if;

            if up8 = '1' then--stage 9
                r9 <= sh8 + 1;
            else
                r9 <= sh8;
            end if;

            y10 <= resize(r9, 33) + resize(zp(9), 33);--stage 10

            if y10 < resize(amin(10), 33) then--stage 11: clamp to the activation range
                o11 <= amin(10);
            elsif y10 > resize(amax(10), 33) then
                o11 <= amax(10);
            else
                o11 <= resize(y10, 8);
            end if;
        end if;
    end process;

end architecture rtl;
