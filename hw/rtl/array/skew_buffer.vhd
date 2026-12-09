--per-lane delay line used to skew data into and out of the systolic array
--lane i is delayed by i clocks, or by lanes-1-i clocks when reverse = true
--a lane with a delay of 0 is a plain wire

library ieee;
use ieee.std_logic_1164.all;

entity skew_buffer is
    generic(
        lanes : integer := 8;--number of lanes
        width : integer := 8;--bits per lane
        reverse : boolean := false--false: delay = lane index, true: delay = lanes-1-lane index
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;--active-low synchronous reset, clears every stage
        din : in std_logic_vector(lanes*width-1 downto 0);--lane i at bits (i+1)*width-1 downto i*width
        dout : out std_logic_vector(lanes*width-1 downto 0)
    );
end skew_buffer;

architecture rtl of skew_buffer is

    function lane_delay(i : integer) return integer is
    begin
        if reverse then
            return lanes-1-i;
        else
            return i;
        end if;
    end function;

begin

    gen_lane : for i in 0 to lanes-1 generate
        constant depth : integer := lane_delay(i);
    begin

        gen_wire : if depth = 0 generate
            dout((i+1)*width-1 downto i*width) <= din((i+1)*width-1 downto i*width);
        end generate;

        gen_delay : if depth > 0 generate
            type stage_array is array (1 to depth) of std_logic_vector(width-1 downto 0);
            signal stages : stage_array;
        begin
            process(clk) is
            begin
                if rising_edge(clk) then
                    if rstn = '0' then
                        stages <= (others => (others => '0'));
                    else
                        stages(1) <= din((i+1)*width-1 downto i*width);
                        for s in 2 to depth loop
                            stages(s) <= stages(s-1);
                        end loop;
                    end if;
                end if;
            end process;
            dout((i+1)*width-1 downto i*width) <= stages(depth);
        end generate;

    end generate;

end architecture rtl;
