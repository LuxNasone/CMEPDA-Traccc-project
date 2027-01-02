#pragma once   

#include <cmath>
#include <cstddef>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <numbers>
#include <chrono>

namespace utils{

    /**
     * @brief Removes the spaces, tabs and carriage returns at the beginning and at the end of a string
     * @param text : (const std::string) input string
     * @return The trimmed string
     */

    inline std::string trim(const std::string& text) {
        const auto first = text.find_first_not_of(" \t\r");
        if (first == std::string::npos) {return "";}
        const auto last = text.find_last_not_of(" \t\r");
        return text.substr(first, last - first + 1u);
    }

    /**
     * @brief Splits a comma separated line (e.g. a CSV row) into its fields
     * @param line : (const std::string) input string
     * @return a std::vector<std::string> with all the fields, in order
     */

    inline std::vector<std::string> split(const std::string& line) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;

        while (std::getline(stream, field, ',')) {fields.push_back(field);}

        return fields;
    }


    /**
     * @brief Reads a configuration file of "key = value" lines ("#" for comments); the empty lines are skipped
     * @param file : (std::istream) input file, already open
     * @param use : function called for every line, in order, with its number, the key and the value
     * @param invalid : function called for a line without "=", with its number and its text; it must throw
     */

    template <typename Use, typename Invalid>
    void read_key_values(std::istream& file, Use&& use, Invalid&& invalid) {
        std::string raw;
        unsigned int number = 0;
        while (std::getline(file, raw)) {
            ++number;
            const std::string line = trim(raw.substr(0, raw.find('#')));
            if (line.empty()) {continue;}

            const auto equal = line.find('=');
            if (equal == std::string::npos) {invalid(number, line); continue;}

            use(number, trim(line.substr(0, equal)), trim(line.substr(equal + 1)));
        }
    }

    inline double to_double(const std::string& key, const std::string& value) {
        std::size_t used = 0;
        double result = 0.;

        try {result = std::stod(value, &used);
        } catch (const std::exception&) {used = 0;}

        if (used == 0 || used != value.size() || !std::isfinite(result)) {throw std::runtime_error("Invalid value for " + key + ": " + value);}

        return result;
    }

    inline unsigned int to_unsigned(const std::string& key, const std::string& value) {
        std::size_t used = 0;
        unsigned long result = 0;

        try {result = value.empty() || value.front() == '-' ? 0 : std::stoul(value, &used);
        } catch (const std::exception&) {used = 0;}

        if (used == 0 || used != value.size() || result > std::numeric_limits<unsigned int>::max()) {throw std::runtime_error("Invalid value for " + key + ": " + value);}

        return static_cast<unsigned int>(result);
    }

    inline double wrap(double angle) {
        constexpr double two_pi = 2. * std::numbers::pi;
        angle = std::fmod(angle + std::numbers::pi, two_pi);

        if (angle < 0.) {angle += two_pi;}

        return angle - std::numbers::pi;
    }

    using clock_type = std::chrono::steady_clock;

    inline double ms_since(clock_type::time_point start) {return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();}

    inline double ms_between(clock_type::time_point from, clock_type::time_point to) {return std::chrono::duration<double, std::milli>(to - from).count();}

    /// @brief Measures the time spent in a scope and writes it, in ms, to a double when the scope ends
    class scope_timer {
        public:

        //Constructor : asks for the ending and starting time (now stands for when the object is created)
        explicit scope_timer(double& out) : m_out(out), m_start(clock_type::now()) {}

        // Destrcutor : sets out as the timelapse bewteen start and now at the moment of destruction
        ~scope_timer() { m_out = ms_between(m_start, clock_type::now()); }

        // Rule of three : copy and assignement operator, they block copy and copy assignement
        scope_timer(const scope_timer&) = delete;
        scope_timer& operator=(const scope_timer&) = delete;

        private:

        double& m_out;                    ///< Where the elapsed time is written [ms]
        clock_type::time_point m_start;   ///< Start time, set at construction
    };
}
