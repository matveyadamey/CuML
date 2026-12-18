"""One CPU/RAM lease broker shared across model and submember concurrency."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading

_NATIVE_CONTROL = threading.Lock()


def estimate_fit_ram_gib(*, source_rows: int, source_columns: int,
                         train_rows: int, design_columns: int,
                         base_gib: float = 1.25,
                         source_frame_factor: float = 1.5,
                         design_factor: float = 5.0,
                         bytes_per_value: int = 8) -> float:
    """Estimate one native fit's working set from the actual selected rows.

    The source-frame term covers the complete loaded frame/cache overhead; the
    design term covers transformed train rows, learner/Pools and temporary
    numerical work. This is an estimate, never a clamp: FitBudget.lease()
    rejects any value above the configured total.
    """
    values = (source_rows, source_columns, train_rows, design_columns)
    if any(isinstance(v, bool) or int(v) < 0 for v in values):
        raise ValueError("row/column counts must be non-negative integers")
    if bytes_per_value <= 0 or base_gib <= 0 or source_frame_factor <= 0 or design_factor <= 0:
        raise ValueError("RAM estimate constants must be positive")
    gib = float(1024 ** 3)
    source_bytes = int(source_rows) * int(source_columns) * int(bytes_per_value)
    design_bytes = int(train_rows) * int(design_columns) * int(bytes_per_value)
    return float(base_gib + (source_frame_factor * source_bytes + design_factor * design_bytes) / gib)


class FitBudget:
    def __init__(self, cpu_threads=12, ram_gib=12., *, physical_ram_gib=None, os_reserve_gib=0.):
        if cpu_threads < 1 or ram_gib <= 0 or os_reserve_gib < 0:
            raise ValueError('positive CPU/RAM and non-negative reserve required')
        self.cpu_threads, self.ram_gib = int(cpu_threads), float(ram_gib)
        self.physical_ram_gib = None if physical_ram_gib is None else float(physical_ram_gib)
        self.os_reserve_gib = float(os_reserve_gib)
        self.available_ram_gib = None
        if self.physical_ram_gib is not None:
            try:
                import psutil
                self.available_ram_gib = float(psutil.virtual_memory().available) / (1024 ** 3)
            except Exception as exc:
                raise RuntimeError('psutil is required for physical RAM admission') from exc
            self.effective_ram_gib = min(self.ram_gib, self.available_ram_gib - self.os_reserve_gib)
            if self.effective_ram_gib <= 0:
                raise ValueError('available RAM after OS reserve cannot admit any fit')
        else:
            self.effective_ram_gib = self.ram_gib
        self._condition = threading.Condition()
        self._local = threading.local()
        self._threads = self._ram = self._jobs = 0
        self._peak_threads = self._peak_ram = self._peak_jobs = 0

    @contextmanager
    def lease(self, *, threads=1, ram_gib=1.):
        threads, ram_gib = int(threads), float(ram_gib)
        if threads < 1 or threads > self.cpu_threads or ram_gib <= 0 or ram_gib > self.effective_ram_gib:
            raise ValueError('fit request exceeds available total CPU/RAM budget')
        if getattr(self._local, 'leased', False):
            raise RuntimeError('nested fit lease is forbidden; scheduling must not hold an outer fit lease')
        with self._condition:
            self._condition.wait_for(lambda: self._threads + threads <= self.cpu_threads
                                    and self._ram + ram_gib <= self.effective_ram_gib)
            self._threads += threads; self._ram += ram_gib; self._jobs += 1
            self._peak_threads = max(self._peak_threads, self._threads)
            self._peak_ram = max(self._peak_ram, self._ram)
            self._peak_jobs = max(self._peak_jobs, self._jobs)
        self._local.leased = True
        try:
            yield {'threads': threads, 'ram_gib': ram_gib}
        finally:
            self._local.leased = False
            with self._condition:
                self._threads -= threads; self._ram -= ram_gib; self._jobs -= 1
                self._condition.notify_all()

    def map(self, function, items):
        items = list(items)
        if not items:
            return []
        depth = getattr(self._local, 'depth', 0)
        if depth >= 2:
            return [function(item) for item in items]
        def invoke(item):
            previous = getattr(self._local, 'depth', 0)
            self._local.depth = depth + 1
            try:
                return function(item)
            finally:
                self._local.depth = previous
        # Fresh pool per level: no submit-and-wait cycle on a saturated shared executor.
        # Only actual fitting takes global leases; scheduler threads never reserve fit capacity.
        with ThreadPoolExecutor(max_workers=min(len(items), self.cpu_threads),
                                thread_name_prefix=f'stage4-level{depth}') as pool:
            return list(pool.map(invoke, items))

    @contextmanager
    def native_limits(self, blas_threads=1):
        """One controlling thread sets process-wide BLAS limits for the whole run.

        Never call threadpoolctl from an individual fit/worker: Windows OpenBLAS
        shares a process-global pool. CatBoost still receives its leased threads.
        """
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError('native thread limits must be set by the main controlling thread')
        if not 1 <= int(blas_threads) <= self.cpu_threads:
            raise ValueError('invalid native thread cap')
        from threadpoolctl import threadpool_limits
        with _NATIVE_CONTROL:
            with threadpool_limits(limits=int(blas_threads), user_api='blas'):
                yield self

    def snapshot(self):
        with self._condition:
            return {'cpu_threads': self.cpu_threads, 'scheduler_capacity': self.cpu_threads,
                    'ram_gib': self.ram_gib, 'effective_ram_gib': self.effective_ram_gib,
                    'physical_ram_gib': self.physical_ram_gib,
                    'available_ram_gib': self.available_ram_gib,
                    'os_reserve_gib': self.os_reserve_gib,
                    'leased_threads': self._threads, 'leased_ram_gib': self._ram, 'active_jobs': self._jobs,
                    'peak_leased_threads': self._peak_threads, 'peak_leased_ram_gib': self._peak_ram,
                    'peak_fit_jobs': self._peak_jobs, 'ram_semantics': 'declared leases; actual peak RSS must also be measured'}
