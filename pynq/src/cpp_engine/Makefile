CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fopenmp -pthread
LDFLAGS := -pthread
UNAME_M := $(shell uname -m)

ifeq ($(findstring arm,$(UNAME_M)),arm)
	CXXFLAGS += -march=armv7-a -mfpu=neon -mfloat-abi=hard -ffast-math
	ifneq ($(wildcard /usr/lib/libcma.so),)
		CXXFLAGS += -DUSE_PYNQ_FPGA_CMA
		LDFLAGS += -lcma
	endif
endif

TARGETS := decode_server tensor_server
HDRS := protocol.hpp tensor_protocol.hpp gemv_backend.hpp llama_engine.hpp fpga_gemv_driver.hpp compact_graph_engine.hpp unimer_neon_kernels.hpp unimer_decoder_engine.hpp

all: $(TARGETS)

decode_server: decode_server.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ decode_server.cpp $(LDFLAGS)

tensor_server: tensor_server.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ tensor_server.cpp $(LDFLAGS)

clean:
	rm -f $(TARGETS)
