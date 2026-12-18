CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fopenmp
UNAME_M := $(shell uname -m)

ifeq ($(findstring arm,$(UNAME_M)),arm)
	CXXFLAGS += -march=armv7-a -mfpu=neon -mfloat-abi=hard -ffast-math
	ifneq ($(wildcard /usr/lib/libcma.so),)
		CXXFLAGS += -DUSE_PYNQ_FPGA_CMA
		LDFLAGS += -lcma
	endif
endif

TARGET := decode_server
SRCS := decode_server.cpp
HDRS := protocol.hpp gemv_backend.hpp llama_engine.hpp fpga_gemv_driver.hpp

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS) $(LDFLAGS)

clean:
	rm -f $(TARGET)
