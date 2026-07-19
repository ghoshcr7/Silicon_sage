# Makefile for the SiliconSage C++ vector-search shared library.
#
# Builds vector_search.cpp into a macOS shared library (.dylib) using clang++.
# The output is placed one directory up (../vector_search.dylib) so it lives in
# the silicon-sage project root and is easy for retriever.py to locate.
#
# Usage:
#   make          # build ../vector_search.dylib
#   make clean    # remove the built library

CXX      := clang++
CXXFLAGS := -O2 -shared -fPIC -std=c++17
TARGET   := ../vector_search.dylib
SRC      := vector_search.cpp

# Default target: compile the shared library.
$(TARGET): $(SRC) vector_search.h
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)
	@echo "Built $(TARGET)"

# Remove build artifacts.
clean:
	rm -f $(TARGET)
	@echo "Cleaned $(TARGET)"

.PHONY: clean
