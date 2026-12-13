--simulation-only true dual port ram standing in for a blk_mem_gen buffer
--port a: testbench side (word index, write on the clock, read without latency)
--port b: core side like blk_mem_gen port b (byte or word address, byte write enables,
--read-first, lat clocks of read latency, dout holds while en is low)

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tb_bram is
    generic(
        data_w : integer := 64;
        depth : integer := 16384;
        lat : integer := 1;
        shift : integer := 3--log2 of bytes per word when b_addr is a byte address, 0 for word addresses
    );
    port(
        clk : in std_logic;

        a_addr : in integer range 0 to depth-1;
        a_we : in std_logic;
        a_din : in std_logic_vector(data_w-1 downto 0);
        a_dout : out std_logic_vector(data_w-1 downto 0);

        b_addr : in std_logic_vector(31 downto 0);
        b_en : in std_logic;
        b_we : in std_logic_vector(data_w/8-1 downto 0);
        b_din : in std_logic_vector(data_w-1 downto 0);
        b_dout : out std_logic_vector(data_w-1 downto 0)
    );
end tb_bram;

architecture sim of tb_bram is

    type mem_t is array (0 to depth-1) of std_logic_vector(data_w-1 downto 0);
    signal mem : mem_t := (others => (others => '0'));
    type pipe_t is array (1 to lat) of std_logic_vector(data_w-1 downto 0);
    signal pipe : pipe_t := (others => (others => '0'));

begin

    process(clk)
        variable bi : integer;
    begin
        if rising_edge(clk) then
            if a_we = '1' then
                mem(a_addr) <= a_din;
            end if;
            if b_en = '1' then
                bi := to_integer(shift_right(unsigned(b_addr), shift));
                assert bi < depth report "tb_bram: port b address out of range" severity failure;
                pipe(1) <= mem(bi);
                for n in 0 to data_w/8-1 loop
                    if b_we(n) = '1' then
                        mem(bi)(8*n+7 downto 8*n) <= b_din(8*n+7 downto 8*n);
                    end if;
                end loop;
            end if;
            for n in 2 to lat loop
                pipe(n) <= pipe(n-1);
            end loop;
        end if;
    end process;

    a_dout <= mem(a_addr);
    b_dout <= pipe(lat);

end architecture sim;
