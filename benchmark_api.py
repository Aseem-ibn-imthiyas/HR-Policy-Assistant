import time
import httpx
import statistics

API_URL = "http://127.0.0.1:8000/api/v1/ask"

PAYLOAD = {"question": "How should an employee submit a formal grievance?"}


def run_benchmark():
    print("\nHR Policy Assistant Performance Benchmark")
    print("=" * 50)

    timings = []

    with httpx.Client(
        timeout=300.0,
        trust_env=False,
    ) as client:

        for i in range(6):
            start = time.perf_counter()

            response = client.post(
                API_URL,
                json=PAYLOAD,
            )

            elapsed = (time.perf_counter() - start) * 1000

            response.raise_for_status()

            result = response.json()
            timings.append(elapsed)

            label = "Cold request" if i == 0 else f"Warm request #{i}"

            print(
                f"{label}: {elapsed:.2f} ms | "
                f"HTTP {response.status_code} | "
                f"Status: {result['status']}"
            )

    warm_times = timings[1:]

    print("\n" + "=" * 50)
    print("BENCHMARK SUMMARY")
    print("=" * 50)

    print(f"Cold request:       {timings[0]:.2f} ms")
    print(f"Warm average:       {statistics.mean(warm_times):.2f} ms")
    print(f"Fastest warm:       {min(warm_times):.2f} ms")
    print(f"Slowest warm:       {max(warm_times):.2f} ms")
    print(f"Warm median:        {statistics.median(warm_times):.2f} ms")

    print("=" * 50)


if __name__ == "__main__":
    run_benchmark()
