#!/usr/bin/env python3
"""Sequential Monte Carlo (particle filter) for state estimation."""
import sys, random, math

class ParticleFilter:
    def __init__(self, n_particles=1000, process_noise=1.0, meas_noise=2.0):
        self.n = n_particles; self.pn, self.mn = process_noise, meas_noise
        self.particles = [random.gauss(0, 10) for _ in range(n_particles)]
        self.weights = [1.0/n_particles]*n_particles
    def predict(self, control=0):
        self.particles = [p + control + random.gauss(0, self.pn) for p in self.particles]
    def update(self, measurement):
        for i, p in enumerate(self.particles):
            self.weights[i] = math.exp(-0.5*((measurement-p)/self.mn)**2)
        total = sum(self.weights)
        self.weights = [w/total for w in self.weights]
    def resample(self):
        cum = []; s = 0
        for w in self.weights: s += w; cum.append(s)
        new = []
        for _ in range(self.n):
            r = random.random()
            for i, c in enumerate(cum):
                if r <= c: new.append(self.particles[i]); break
        self.particles = new; self.weights = [1.0/self.n]*self.n
    def estimate(self):
        return sum(p*w for p,w in zip(self.particles, self.weights))

def main():
    random.seed(42); pf = ParticleFilter(500)
    true_pos = 0
    for t in range(15):
        true_pos += 2
        meas = true_pos + random.gauss(0, 2)
        pf.predict(control=2); pf.update(meas); pf.resample()
        est = pf.estimate()
        print(f"t={t:2d} true={true_pos:5.1f} meas={meas:5.1f} est={est:5.2f} err={abs(est-true_pos):.2f}")

if __name__ == "__main__": main()
