import time

def timer(foo):
    def wrapper(*args, **kwargs):
        t1 = time.perf_counter()
        result = foo(*args, **kwargs)
        t2 = time.perf_counter()
        print(f"\u001B[32m`{foo.__name__}` ran in {t2 - t1:.5e} sec.\033[0m\n")
        return result
    return wrapper