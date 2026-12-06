#ifndef waveform_h
#define waveform_h

#include <pybind11/pybind11.h>
namespace py = pybind11;

// Per-channel waveform types and the VDetector/NESTcalc methods that use them
void init_waveform(py::module& m);

#endif
