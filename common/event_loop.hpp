/**
 * @file event_loop.hpp
 * @brief Loop over the events shared by several threads, used by the reconstruction programs (traccc.hpp, hough.cpp).
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace utils {

/**
 * @brief Threads that take the next free event from a shared counter. The first error stops the loop and is kept,
 *        to be thrown again in the main thread with rethrow_error().
 */
class event_loop {
    public:

    /// @param n_events Number of events to process
    explicit event_loop(std::size_t n_events) : m_n_events(n_events) {}

    event_loop(const event_loop&) = delete;
    event_loop& operator=(const event_loop&) = delete;

    /**
     * @brief Starts the threads.
     * @param n_threads Number of threads.
     * @param work Function run by every thread, called with the index of the thread.
     */
    template <typename F>
    void start(unsigned int n_threads, const F& work) {
        m_threads.reserve(n_threads);
        for (unsigned int t = 0; t < n_threads; ++t) {m_threads.emplace_back(work, t);}
    }

    /// @brief Waits for the end of all the threads
    void join() {for (std::thread& t : m_threads) {t.join();}}

    /// @brief Runs @p f; if it throws, keeps the error (only the first one) and stops the loop
    template <typename F>
    void protect(F&& f) {
        try {
            f();
        } catch (...) {
            const std::lock_guard<std::mutex> lock(m_error_mutex);
            if (!m_first_error) {m_first_error = std::current_exception();}
            m_failed = true;
        }
    }

    /// @brief Called by a thread: processes the free events with @p f (called with the position of the event) until they end or a thread fails
    template <typename F>
    void process(F&& f) {
        protect([&] {
            while (!m_failed) {
                const std::size_t i = m_next_event.fetch_add(1);
                if (i >= m_n_events) {break;}
                f(i);
            }
        });
    }

    /// @brief Throws the first error of the threads, if any. To be called after join()
    void rethrow_error() const {if (m_first_error) {std::rethrow_exception(m_first_error);}}

    private:

    std::size_t m_n_events;                    ///< Number of events to process
    std::atomic<std::size_t> m_next_event{0};  ///< Next free event
    std::atomic<bool> m_failed{false};         ///< true after the first error
    std::exception_ptr m_first_error;          ///< First error of the threads
    std::mutex m_error_mutex;                  ///< Mutex of m_first_error
    std::vector<std::thread> m_threads;        ///< Threads started by start()
};

}  // namespace utils
