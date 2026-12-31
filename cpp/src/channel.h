// A queue between threads that wakes up who waits for it, also when there is no more
// to come. With a capacity, who fills it waits for room.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>

template <typename Item>
class Channel {
public:
    // At most `capacity` items wait in it.
    explicit Channel(std::size_t capacity = std::numeric_limits<std::size_t>::max())
        : capacity_(capacity) {}

    // Waits for room. The item is dropped if the channel is or gets closed.
    void push(Item item) {
        {
            std::unique_lock lock(mutex_);
            changed_.wait(lock,
                          [this] { return closed_ || items_.size() < capacity_; });
            if (closed_) return;
            items_.push_back(std::move(item));
        }
        changed_.notify_all();
    }

    // Waits for the next item. Nothing once the channel is closed and empty.
    std::optional<Item> pop() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return closed_ || !items_.empty(); });
        if (items_.empty()) return std::nullopt;
        Item item = std::move(items_.front());
        items_.pop_front();
        lock.unlock();
        changed_.notify_all();
        return item;
    }

    // Says that no item is pushed after this one. The items in it can still be taken.
    void close() {
        {
            const std::lock_guard lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    // Also throws the items away.
    void discard() {
        {
            const std::lock_guard lock(mutex_);
            items_.clear();
        }
        close();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Item> items_;
    std::size_t capacity_;
    bool closed_ = false;
};
