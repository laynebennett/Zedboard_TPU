# PC build of the TPU application (no board): the same tests, with the bit-exact software model of a
# TPU job in place of the hardware. From sw/:
#   make          build build/main
#   make run      build, then run it (prints RESULT: PASS when every check passes)
#   make clean    delete build/

CXX      ?= g++
CXXFLAGS ?= -O3
CXXFLAGS += -Wall -Werror -pedantic -std=c++11
INC      = -Iapp -Idriver -I../model/mobilenet_v1/hw -I../model/lab7_cnn/hw

BDIR = build
SRCS = $(wildcard app/*.cpp)
OBJS = $(patsubst app/%.cpp,$(BDIR)/%.o,$(SRCS))
DEPS = $(OBJS:.o=.d)

.PHONY: all build run clean
all: build
build: $(BDIR)/main

$(BDIR)/main: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@

$(BDIR)/%.o: app/%.cpp
	@mkdir -p $(BDIR)
	$(CXX) $(CXXFLAGS) $(INC) -MMD -MP -c $< -o $@

run: build
	./$(BDIR)/main

clean:
	rm -rf $(BDIR)

-include $(DEPS)
