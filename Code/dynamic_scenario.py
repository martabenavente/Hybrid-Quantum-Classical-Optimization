import numpy as np

import functionsSetup as fs
from generate_scenario import compute_interference


L_REALISTIC = fs.L_DEFAULT          ## APs in the area at fs.AP_DENSITY
K_REALISTIC = fs.K_DEFAULT          ## UEs in the area at fs.UE_DENSITY
CARRIER_HZ = fs.B                   ## 20 MHz per antenna
CAPACITY_REALISTIC = 4              ## users (channels) per antenna
CHANNEL_HZ = CARRIER_HZ / CAPACITY_REALISTIC

## Uplink fractional power control (Bjornson & Sanguinetti, cell-free):
## p_k = p_max * (sum_{l in M_k} beta_kl)^v / max_i (sum_{l in M_i} beta_il)^v,  v in [-1, 0].
## One antenna per user, so M_k = {a} and it is computed per link: p[a, k] = p_max * (beta_ak / beta_ref)^v,
## what k sends if a serves it. beta_ref = min_i max_l beta_il: the weakest user, on its best antenna,
## is at p_max. Links weaker than beta_ref are capped at p_max.
P_MAX_MW = 100.0                    ## 20 dBm
FPC_V = -0.5                        ## 0: everyone at p_max, -1: full inversion (~max-min fair)

## Dynamics: 20-50% of the users change per timeslot, which is a timeslot of 3-9 s
## (linear in the fraction drawn). Users that move do it at their speed for the whole slot.
CHANGE_RANGE = (0.2, 0.5)
SLOT_RANGE_S = (3.0, 9.0)
PEDESTRIAN_MPS = 1.3                ## measured urban walking speed (4.7 km/h): 3.9-11.7 m per slot
VEHICLE_MPS = 8.3                   ## 30 km/h, dense-urban traffic: 25-75 m per slot
VEHICLE_SHARE = 0.2                 ## share of the users in a vehicle


class DynamicScenario:

    def __init__(self, L=L_REALISTIC, K=K_REALISTIC, N=1, tau_p=4, ASD_varphi=10 * (np.pi / 180), numActiveAPs=5,
                 grid=True, semilla=2, p_max_mW=P_MAX_MW, fpc_v=FPC_V,
                 change_range=CHANGE_RANGE, churn_share=0.5, slot_range_s=SLOT_RANGE_S,
                 vehicle_share=VEHICLE_SHARE, speeds_mps=(PEDESTRIAN_MPS, VEHICLE_MPS),
                 interference_scope="all", channel_Hz=CHANNEL_HZ, fast_shadow=False):
        ## channel_Hz: bandwidth of one user's channel (5 MHz).
        ## fast_shadow: see fs.generateSetup (needed for large K).
        ## functionsSetup computes the noise over its full B; a user transmitting
        ## p in a narrower channel sees B / channel_Hz times less noise.
        (self.gain, _, self.active, _, self.pilot,
         ap_pos, ue_pos, self.shadow) = fs.generateSetup(
            L=L, K=K, N=N, tau_p=tau_p, ASD_varphi=ASD_varphi, numActiveAPs=numActiveAPs,
            grid=grid, semilla=semilla, return_state=True, fast_shadow=fast_shadow,
        )
        self.L, self.K, self.tau_p, self.numActiveAPs = L, K, tau_p, numActiveAPs
        self.ap_pos = np.asarray(ap_pos).ravel()
        self.ue_pos = np.asarray(ue_pos).ravel()
        self.p_max_mW, self.fpc_v = p_max_mW, fpc_v
        self.change_range = change_range
        self.churn_share = churn_share
        self.slot_range_s = slot_range_s
        self.vehicle_share = vehicle_share
        self.speeds_mps = speeds_mps
        self.interference_scope = interference_scope
        self.channel_Hz = float(fs.B if channel_Hz is None else channel_Hz)
        self.rng = np.random.default_rng(None if semilla is False else semilla + 1)
        self.vehicle = self.rng.random(K) < vehicle_share        ## per seat, redrawn on arrival
        self.slot_s = 0.0

        self.uids = np.arange(K)
        self.next_uid = K
        self.t = 0
        self.arrived, self.moved = [], []

    ## Per UE updates.

    def _update_gains(self, k):
        """Gain column and active cluster of seat k from its position and shadowing."""
        d = np.sqrt(fs.distanceVertical ** 2 + np.abs(fs.offset(self.ap_pos, self.ue_pos[k])) ** 2)
        self.gain[:, k] = fs.constantTerm - fs.alpha * np.log10(d) + self.shadow[k] - fs.noiseVariancedBm
        self.active[k] = np.argsort(d)[:self.numActiveAPs]

    ## Included although not relevant for this project (we asume there's enough channel
    ## for pilot contamination to be out of the map)
    def _assign_pilot(self, k):
        """Same rule as functionsSetup: pilot with least received power at k's master AP."""
        master = np.argmax(self.gain[:, k])
        others = np.arange(self.K) != k
        power = [np.sum(fs.db2pow(self.gain[master, others & (self.pilot == p)])) for p in range(self.tau_p)]
        self.pilot[k] = int(np.argmin(power))

    def tx_power_mW(self):
        """(L, K) uplink transmit power of user k when served by antenna a, fractional power control."""
        ref_dB = self.gain.max(axis=0).min()                      ## weakest user's best link
        return self.p_max_mW * np.minimum(1.0, fs.db2pow(self.fpc_v * (self.gain - ref_dB)))

    ## timeslots

    def step(self):
        """Advance one timeslot and return its snapshot."""
        frac = self.rng.uniform(*self.change_range)
        self.slot_s = float(np.interp(frac, self.change_range, self.slot_range_s))
        changed = self.rng.choice(self.K, size=int(round(frac * self.K)), replace=False)
        n_churn = int(round(self.churn_share * len(changed)))
        self.arrived = sorted(int(k) for k in changed[:n_churn])
        self.moved = sorted(int(k) for k in changed[n_churn:])

        for k in self.moved:
            d = self.speeds_mps[int(self.vehicle[k])] * self.slot_s
            pos = self.ue_pos[k] + d * np.exp(1j * self.rng.uniform(0, 2 * np.pi))
            self.ue_pos[k] = fs.wrap(pos)          ## leaves on one edge, enters on the opposite one
            a = 2 ** (-d / fs.decorr)
            self.shadow[k] = a * self.shadow[k] + np.sqrt(1 - a ** 2) * fs.sigma_sf * self.rng.standard_normal(self.L)
            self._update_gains(k)

        for k in self.arrived:
            self.ue_pos[k] = complex(*self.rng.uniform(0, fs.squarelength, 2))
            self.shadow[k] = fs.sigma_sf * self.rng.standard_normal(self.L)   ## new UE independent shadowing
            self.vehicle[k] = self.rng.random() < self.vehicle_share
            self.uids[k] = self.next_uid
            self.next_uid += 1
            self._update_gains(k)
        for k in self.arrived:   ## after all positions are known
            self._assign_pilot(k)

        self.t += 1
        return self.snapshot()

    def snapshot(self):
        """Inputs of the current timeslot, in the same form as get_data."""
        p_mW = self.tx_power_mW()
        powgain = p_mW * (fs.B / self.channel_Hz) * fs.db2pow(self.gain)
        distances = np.sqrt(fs.distanceVertical ** 2 + np.abs(fs.offset(self.ap_pos[:, None], self.ue_pos[None, :])) ** 2)
        return {
            "t": self.t,
            "distances": distances,          ## (L, K) AP-UE distance in m
            "ap_pos": self.ap_pos.copy(),
            "ue_pos": self.ue_pos.copy(),
            "active_APs": self.active.copy(),
            "gainOverNoisedB": self.gain.copy(),
            "p_mW": p_mW,                    ## (L, K) transmit power of k towards antenna a
            "powgain": powgain,
            "pilotIndex": self.pilot.copy(),
            ## Approximate with per-link power: k is counted at power p[l, k] at every AP l (unused downstream).
            "interference_matrix": compute_interference(powgain, self.active, self.interference_scope),
            "uids": self.uids.copy(),
            "channel_Hz": self.channel_Hz,   ## to turn bits/s/Hz into bits/s.
            "arrived": list(self.arrived),   ## seats with a new UE in this timeslot.
            "moved": list(self.moved),       ## seats whose UE moved into this timeslot.
            "slot_s": self.slot_s,           ## duration of the slot that led here (0 for the first).
            "vehicle": self.vehicle.copy(),  ## (K,) True for users in a vehicle.
        }

    def run(self, T):
        """Snapshots of T timeslots: the initial scenario, then T-1 steps."""
        return [self.snapshot()] + [self.step() for _ in range(T-1)]
