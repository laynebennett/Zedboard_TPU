--collects the one-clock results of one array column onto a single output
--in an output-stationary array the pes of a column finish one clock apart (row 0 first),
--so at most one pe of the column is valid in any clock as long as every tile has k >= rows beats
--out_row is the index of the pe that produced out_data

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity column_collect is
    generic(
        rows : integer := 8;--pes in the column
        row_w : integer := 3;--bits needed for a row index
        acc_w : integer := 32--result width
    );
    port(
        clk : in std_logic;--only used by the simulation check
        in_valid : in std_logic_vector(rows-1 downto 0);--bit i = pe in row i
        in_data : in std_logic_vector(rows*acc_w-1 downto 0);--row i at bits (i+1)*acc_w-1 downto i*acc_w
        out_valid : out std_logic;
        out_row : out std_logic_vector(row_w-1 downto 0);
        out_data : out std_logic_vector(acc_w-1 downto 0)
    );
end column_collect;

architecture rtl of column_collect is
begin

    process(in_valid, in_data) is
        variable v : std_logic;
        variable r : std_logic_vector(row_w-1 downto 0);
        variable d : std_logic_vector(acc_w-1 downto 0);
    begin
        v := '0';
        r := (others => '0');
        d := (others => '0');
        for i in 0 to rows-1 loop
            if in_valid(i) = '1' then--one-hot, so or-ing the selected rows is a mux
                v := '1';
                r := r or std_logic_vector(to_unsigned(i, row_w));
                d := d or in_data((i+1)*acc_w-1 downto i*acc_w);
            end if;
        end loop;
        out_valid <= v;
        out_row <= r;
        out_data <= d;
    end process;

    --synthesis translate_off
    process(clk) is
        variable n : integer;
    begin
        if rising_edge(clk) then
            n := 0;
            for i in 0 to rows-1 loop
                if in_valid(i) = '1' then
                    n := n+1;
                end if;
            end loop;
            assert n <= 1
                report "column_collect: two results in one clock (a tile had fewer than rows beats)"
                severity failure;
        end if;
    end process;
    --synthesis translate_on

end architecture rtl;
