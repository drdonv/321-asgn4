import argparse
import multiprocessing as mp
import time
from typing import List, Optional, Tuple

import bcrypt
from nltk.corpus import words as nltk_words


def load_dictionary(min_len: int = 6, max_len: int = 10) -> List[str]:
    # Load the NLTK words corpus and filter to words between specified lengths.
    word_list = nltk_words.words()

    # Use a set to dedupe (the corpus can include repeats), then sort for consistency.
    filtered = set()
    for w in word_list:
        w = w.lower()
        if w.isalpha() and min_len <= len(w) <= max_len:
            filtered.add(w)

    result = sorted(filtered)
    print(f"Loaded dictionary with {len(result)} words (length {min_len}-{max_len}).")
    return result


def load_shadow(path: str) -> List[Tuple[str, str]]:
    # Load the shadow file and return a list of (username, bcrypt_hash).

    entries: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            user, hash_str = line.split(":", 1)
            entries.append((user.strip(), hash_str.strip()))

    return entries


def worker_check_chunk(args: Tuple[bytes, List[str]]) -> Optional[str]:
    """
    Worker function for multiprocessing.
    Given a bcrypt hash (bytes) and a chunk of candidate words,
    return the first matching password or None.
    """

    hash_bytes, chunk = args
    # Each worker tries its chunk sequentially.
    for candidate in chunk:
        if bcrypt.checkpw(candidate.encode("utf-8"), hash_bytes):
            return candidate
    return None

def crack_user_multi(
    user: str, hash_str: str, candidates: List[str], processes: int
) -> Tuple[Optional[str], float]:
    """
    Multiprocessing cracking for one user.

    - Take bcrypt hash for user.
    - Split the dict into chunks.
    - Give each chunk to a different worker process.
    - As soon as one worker finds a match, stop everyone else.
    - Return the found password (or None) and length of time.
    """

    print(f"Cracking password for user {user} using {processes} processes...")
    start = time.perf_counter()
    hash_bytes = hash_str.encode("utf-8")

    total = len(candidates)

    # Split the dictionary into roughly equal chunks so each process gets a share.
    chunk_size = (total + processes - 1) // processes
    chunks: List[List[str]] = []
    for i in range(0, total, chunk_size):
        chunks.append(candidates[i : i + chunk_size])

    found_password: Optional[str] = None

    # Pool manages a group of worker processes for us.
    with mp.Pool(processes=processes) as pool:
        try:
            # Each task is one (hash, chunk) pair. All workers check the SAME hash.
            tasks = ((hash_bytes, chunk) for chunk in chunks)
            for result in pool.imap_unordered(worker_check_chunk, tasks):
                if result is not None:
                    found_password = result
                    # Once one process finds it, stop the rest
                    pool.terminate()
                    break
        finally:
            # cleanup
            pool.close()
            pool.join()

    elapsed = time.perf_counter() - start

    if found_password is not None:
        print(f"  Found password for {user}: {found_password} in {elapsed:.2f} seconds")
    else:
        print(f"  No password found for {user} in dictionary (searched {len(candidates)} words).")

    return found_password, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shadow-file", "-s", default="shadow.txt")
    parser.add_argument("--min-len", type=int, default=6)
    parser.add_argument("--max-len", type=int, default=10)
    parser.add_argument("--processes", "-p", type=int, default=mp.cpu_count())
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load dictionary
    dictionary = load_dictionary(min_len=args.min_len, max_len=args.max_len)
    shadow_entries = load_shadow(args.shadow_file)

    print(f"Loaded {len(shadow_entries)} shadow entries from {args.shadow_file}.")
    print(f"Using {args.processes} processes.\n")

    results: List[Tuple[str, Optional[str], float]] = []
    overall_start = time.perf_counter()

    # Crack users one at a time (but each user uses multiple processes internally).
    for user, hash_str in shadow_entries:
        password, seconds = crack_user_multi(
            user=user,
            hash_str=hash_str,
            candidates=dictionary,
            processes=args.processes,
        )
        results.append((user, password, seconds))

    overall_elapsed = time.perf_counter() - overall_start

    print("\n=== Cracking Summary ===")
    print("User\tPassword\tTime_seconds")
    for user, password, seconds in results:
        pw_display = password if password is not None else "<not found>"
        print(f"{user}\t{pw_display}\t{seconds:.2f}")

    print(f"\nTotal runtime (seconds): {overall_elapsed:.2f}")
    print(f"Dictionary size: {len(dictionary)}")
    print(f"Processes used: {args.processes}")


if __name__ == "__main__":
    main()

