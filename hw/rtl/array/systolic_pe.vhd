--output-stationary processing element: one piped_mac plus forwarding registers
--the activation (with its valid and last flags) moves one pe to the right per clock
--the weight moves one pe down per clock
--the pe accumulates a*b for every valid beat and emits its sum on the last beat of a tile
--the mac never sees back-pressure, so a result is valid for exactly one clock

library ieee;
use ieee.std_logic_1164.all;

entity systolic_pe is
    generic(
        data_w : integer := 8--operand width
    );
    port(
        clk : in std_logic;
        rstn : in std_logic;--active-low synchronous reset

        a_in : in std_logic_vector(data_w-1 downto 0);--activation from the left
        valid_in : in std_logic;--a_in and b_in hold a real beat
        last_in : in std_logic;--last beat of the tile
        b_in : in std_logic_vector(data_w-1 downto 0);--weight from above

        a_out : out std_logic_vector(data_w-1 downto 0);--to the right neighbour
        valid_out : out std_logic;
        last_out : out std_logic;
        b_out : out std_logic_vector(data_w-1 downto 0);--to the neighbour below

        res_valid : out std_logic;--one-clock pulse with the finished sum
        res_data : out std_logic_vector(31 downto 0)
    );
end systolic_pe;

architecture rtl of systolic_pe is

    signal mac_tdata : std_logic_vector(2*data_w-1 downto 0);

begin

    mac_tdata <= a_in & b_in;

    u_mac : entity work.piped_mac
        generic map(
            c_data_width => data_w,
            c_use_init => false--bias is added after the array, so the mac is a pure multiply-accumulate
        )
        port map(
            aclk => clk,
            aresetn => rstn,
            sd_axis_tready => open,--always '1' because mo_axis_tready is tied high
            sd_axis_tdata => mac_tdata,
            sd_axis_tlast => last_in,
            sd_axis_tuser => '0',--bias is added after the array
            sd_axis_tvalid => valid_in,
            sd_axis_tid => (others => '0'),
            mo_axis_tvalid => res_valid,
            mo_axis_tdata => res_data,
            mo_axis_tlast => open,
            mo_axis_tready => '1',--results are collected the clock they appear
            mo_axis_tid => open
        );

    process(clk) is
    begin
        if rising_edge(clk) then
            if rstn = '0' then
                a_out <= (others => '0');
                valid_out <= '0';
                last_out <= '0';
                b_out <= (others => '0');
            else
                a_out <= a_in;
                valid_out <= valid_in;
                last_out <= last_in;
                b_out <= b_in;
            end if;
        end if;
    end process;

end architecture rtl;
