import argparse
import multiprocessing as mp
import sys
import time
from typing import List, Optional, Tuple

import bcrypt

try:
    import nltk
    from nltk.corpus import words as nltk_words
except ImportError:
    nltk = None
    nltk_words = None


def load_dictionary(min_len: int = 6, max_len: int = 10) -> List[str]:
    """
    Load the NLTK words corpus and filter to alphabetic words
    between min_len and max_len characters (inclusive).
    """
    if nltk is None or nltk_words is None:
        print("Error: nltk is not installed or nltk.corpus.words is unavailable.")
        print("Install nltk and download the 'words' corpus before running this script.")
        print("For example, in Python:\n  import nltk\n  nltk.download('words')")
        sys.exit(1)

    try:
        word_list = nltk_words.words()
    except LookupError:
        print("Error: NLTK 'words' corpus not found.")
        print("Run the following in Python once before using this script:")
        print("  import nltk")
        print("  nltk.download('words')")
        sys.exit(1)

    filtered = set()
    for w in word_list:
        w = w.lower()
        if w.isalpha() and min_len <= len(w) <= max_len:
            filtered.add(w)

    result = sorted(filtered)
    print(f"Loaded dictionary with {len(result)} words (length {min_len}-{max_len}).")
    return result


def load_shadow(path: str) -> List[Tuple[str, str]]:
    """
    Load the shadow file and return a list of (username, bcrypt_hash).
    """
    entries: List[Tuple[str, str]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Split on first colon only: username:hash
                parts = line.split(":", 1)
                if len(parts) != 2:
                    print(f"Skipping malformed line: {line}")
                    continue
                user, hash_str = parts[0].strip(), parts[1].strip()
                if not hash_str.startswith("$2"):
                    print(f"Warning: hash for user {user} does not look like bcrypt: {hash_str}")
                entries.append((user, hash_str))
    except FileNotFoundError:
        print(f"Error: shadow file '{path}' not found.")
        sys.exit(1)

    if not entries:
        print("Error: no valid entries found in shadow file.")
        sys.exit(1)

    return entries


def worker_check_chunk(args: Tuple[bytes, List[str]]) -> Optional[str]:
    """
    Worker function for multiprocessing.
    Given a bcrypt hash (bytes) and a chunk of candidate words,
    return the first matching password or None.
    """
    hash_bytes, chunk = args
    for candidate in chunk:
        if bcrypt.checkpw(candidate.encode("utf-8"), hash_bytes):
            return candidate
    return None


def crack_user_single(
    user: str, hash_str: str, candidates: List[str]
) -> Tuple[Optional[str], float]:
    """
    Simple single-process cracking for one user.
    Returns (password or None, time_seconds).
    """
    print(f"Cracking password for user {user} (single process)...")
    start = time.perf_counter()
    hash_bytes = hash_str.encode("utf-8")

    for candidate in candidates:
        if bcrypt.checkpw(candidate.encode("utf-8"), hash_bytes):
            elapsed = time.perf_counter() - start
            print(f"  Found password for {user}: {candidate} in {elapsed:.2f} seconds")
            return candidate, elapsed

    elapsed = time.perf_counter() - start
    print(f"  No password found for {user} in dictionary (searched {len(candidates)} words).")
    return None, elapsed


def crack_user_multi(
    user: str, hash_str: str, candidates: List[str], processes: int
) -> Tuple[Optional[str], float]:
    """
    Multiprocessing cracking for one user.
    Splits the candidate list into 'processes' chunks and searches in parallel.
    Returns (password or None, time_seconds).
    """
    if processes <= 1:
        return crack_user_single(user, hash_str, candidates)

    print(f"Cracking password for user {user} using {processes} processes...")
    start = time.perf_counter()
    hash_bytes = hash_str.encode("utf-8")

    total = len(candidates)
    if total == 0:
        print("  Dictionary is empty, nothing to try.")
        return None, 0.0

    # Create chunks of roughly equal size
    chunk_size = (total + processes - 1) // processes
    chunks: List[List[str]] = []
    for i in range(0, total, chunk_size):
        chunks.append(candidates[i : i + chunk_size])

    found_password: Optional[str] = None

    with mp.Pool(processes=processes) as pool:
        try:
            tasks = ((hash_bytes, chunk) for chunk in chunks)
            for result in pool.imap_unordered(worker_check_chunk, tasks):
                if result is not None:
                    found_password = result
                    # We can stop other workers once one finds the password.
                    pool.terminate()
                    break
        finally:
            pool.close()
            pool.join()

    elapsed = time.perf_counter() - start

    if found_password is not None:
        print(f"  Found password for {user}: {found_password} in {elapsed:.2f} seconds")
    else:
        print(f"  No password found for {user} in dictionary (searched {len(candidates)} words).")

    return found_password, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple bcrypt password cracker for CPE 321 Task 2."
    )
    parser.add_argument(
        "--shadow-file",
        "-s",
        default="shadow.txt",
        help="Path to the shadow file (default: shadow.txt).",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=6,
        help="Minimum word length to use from dictionary (default: 6).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=10,
        help="Maximum word length to use from dictionary (default: 10).",
    )
    parser.add_argument(
        "--processes",
        "-p",
        type=int,
        default=mp.cpu_count(),
        help="Number of processes to use for cracking (default: number of CPU cores).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dictionary = load_dictionary(min_len=args.min_len, max_len=args.max_len)
    shadow_entries = load_shadow(args.shadow_file)

    print(f"Loaded {len(shadow_entries)} shadow entries from {args.shadow_file}.")
    print(f"Using {args.processes} processes.\n")

    results: List[Tuple[str, Optional[str], float]] = []
    overall_start = time.perf_counter()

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
    # On some platforms (like Windows/macOS with spawn), this guard is required for multiprocessing.
    main()

