from math import log2

def entropy(probs):
    shannon_ent_ind = [p*log2(p) for p in probs]
    return (-1*sum(shannon_ent_ind))


if __name__ == "__main__":
    confident  = [0.91, 0.04, 0.03, 0.01, 0.01]
    uncertain  = [0.22, 0.21, 0.20, 0.19, 0.18]
    
    print(entropy(confident))
    print(entropy(uncertain))