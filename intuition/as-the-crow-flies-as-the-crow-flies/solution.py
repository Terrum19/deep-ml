import numpy as np

def distance(a, b):
    a = np.array(a)
    b = np.array(b)
    return (sum([(a[i]-b[i])**2 for i in range(len(a))]))**.5