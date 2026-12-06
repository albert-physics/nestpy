#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "NEST.hh"
#include "VDetector.hh"
#include "waveform.hh"

namespace py = pybind11;
using namespace pybind11::literals;

using VDetectorClass = py::class_<VDetector, std::unique_ptr<VDetector, py::nodelete>>;
using NESTcalcClass = py::class_<NEST::NESTcalc, std::unique_ptr<NEST::NESTcalc, py::nodelete>>;

// Copy of a vector as a numpy array
static py::array_t<double> to_numpy(const std::vector<double>& values) {
    return py::array_t<double>(values.size(), values.data());
}

void init_waveform(py::module& m) {
    py::class_<WaveformPod>(m, "WaveformPod",
        "Consecutive samples of one channel kept because they passed the pod threshold")
        .def_readonly("channel", &WaveformPod::channel)
        .def_readonly("firstSample", &WaveformPod::firstSample,
            "Index of the first sample; sample k is centred on k * sampleWidth_ns")
        .def_property_readonly("amplitude",
            [](const WaveformPod& pod) { return to_numpy(pod.amplitude); }, "phe per sample")
        .def("__repr__", [](const WaveformPod& pod) {
            return "<WaveformPod channel " + std::to_string(pod.channel) + ", first sample " +
                   std::to_string(pod.firstSample) + ", " + std::to_string(pod.amplitude.size()) +
                   " samples>";
        });

    // Named ChannelWaveform in Python: "Waveform" is already an exported S1/S2 mode value
    py::class_<Waveform>(m, "ChannelWaveform", "Zero-suppressed per-channel waveform of one S1 or S2")
        .def_readonly("sampleWidth_ns", &Waveform::sampleWidth_ns)
        .def_readonly("pods", &Waveform::pods)
        .def_readonly("saturatedArea", &Waveform::saturatedArea,
            "phe removed by clipping samples at the detector's saturation level")
        .def("__len__", [](const Waveform& waveform) { return waveform.pods.size(); });

    // The classes are defined in detector.cpp and bindings.cpp; add the waveform methods to them
    auto vdetector = py::reinterpret_borrow<VDetectorClass>(m.attr("detectors").attr("VDetector"));
    vdetector
        .def_property("numBottomPMTs", &VDetector::get_numBottomPMTs, &VDetector::set_numBottomPMTs,
            "Channels [0, numBottomPMTs) are the bottom array (0: half of numPMTs)")
        .def_property("waveformNoise", &VDetector::get_waveformNoise, &VDetector::set_waveformNoise,
            "Gaussian electronics noise per sample [phe]")
        .def_property("podThreshold", &VDetector::get_podThreshold, &VDetector::set_podThreshold,
            "Samples above this [phe] start a pod")
        .def_property("podPreSamples", &VDetector::get_podPreSamples, &VDetector::set_podPreSamples)
        .def_property("podPostSamples", &VDetector::get_podPostSamples, &VDetector::set_podPostSamples)
        .def_property("saturation", &VDetector::get_saturation, &VDetector::set_saturation,
            "Samples are clipped at this amplitude [phe]")
        .def("AssignChannels", &VDetector::AssignChannels,
            "numPhotoelectrons"_a, "x_mm"_a, "y_mm"_a, "z_mm"_a, "isS2"_a)
        .def("SinglePEPulseIntegral", &VDetector::SinglePEPulseIntegral, "t0_ns"_a, "t1_ns"_a)
        .def("SampleNoise", &VDetector::SampleNoise, "channel"_a)
        .def("MakeWaveform", &VDetector::MakeWaveform, "times_ns"_a, "areas_phe"_a, "channels"_a,
            "Digitised, zero-suppressed per-channel waveform of the given photoelectrons");

    auto nestcalc = py::reinterpret_borrow<NESTcalcClass>(m.attr("NESTcalc"));
    nestcalc
        .def("GetS1Waveform", &NEST::NESTcalc::GetS1Waveform, py::return_value_policy::copy,
            "Per-channel pods of the last GetS1 in Waveform mode")
        .def("GetS2Waveform", &NEST::NESTcalc::GetS2Waveform, py::return_value_policy::copy,
            "Per-channel pods of the last GetS2 in a waveform mode");
}
