"""Timing of the pipeline stages (`StatusKeeper`, the `history` of every result) and of single operations (`StatusMessenger`)."""

from timeit import default_timer

from pydantic import BaseModel


class StatusMessenger(BaseModel, extra='allow'):
    verbose: bool
    operation: str

    def __enter__(self):
        self.status = '...'
        self.t0 = default_timer()
        if self.verbose:
            print(f"{self.operation}\t{self.status}", end='\t')

    def __exit__(self, *args):
        self.dt = float('%.3g' % (default_timer() - self.t0))
        self.status = f'Completed in {self.dt} sec'

        if self.verbose:
            print(self.status)


class StatusKeeper(BaseModel, extra='allow'):
    verbose: bool
    wait_message: str = '...'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.current_process = None
        self.history = {'Total': 0.0}

    def __call__(self, current_process):
        self.current_process = current_process
        return self

    def __enter__(self):
        self.history[self.current_process] = default_timer()
        if self.verbose:
            print(f"{len(self.history) - 1}. {self.current_process}\t{self.wait_message}", end='\t')

    def __exit__(self, *args):
        self.history[self.current_process] = dt = default_timer() - self.history[self.current_process]
        self.history['Total'] += dt
        if self.verbose:
            print(f"Completed in {float('%.3g' % dt)} sec")

    def print_total_time(self):
        if self.verbose:
            print(f"Total elapsed time:\t{float('%.3g' % self.history['Total'])} sec\n")

    def merge(self, other):
        for proc, dt in other.history.items():
            self.history[proc] += dt
