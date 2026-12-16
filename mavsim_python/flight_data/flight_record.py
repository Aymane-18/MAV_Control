"""
flight_record
    - chapter 18: a recorded flight, converted to the book's conventions
      (NED world frame, front-right-down body frame, SI units, radians)

    Each sensor stream keeps its own timestamps (the telemetry and the GPS are
    logged at different rates and are never resampled onto each other here).
    Interpolated values, e.g. for a viewer, come only from state_at(), which
    says when it had to bridge a gap.
"""
import hashlib
import numpy as np
from message_types.msg_state import MsgState


class Stream:
    """one time series: t (s, from the log's clock) and named columns"""
    def __init__(self, name, t, columns, units, max_gap):
        self.name = name
        self.t = np.asarray(t, float)
        self.columns = {k: np.asarray(v, float) for k, v in columns.items()}
        self.units = units
        self.max_gap = max_gap            # a spacing above this is a gap, not a sample interval

    def __getitem__(self, key):
        return self.columns[key]

    def gaps(self):
        """(start, end) of every gap in the stream"""
        if len(self.t) < 2:
            return []
        dt = np.diff(self.t)
        idx = np.nonzero(dt > self.max_gap)[0]
        return [(self.t[i], self.t[i + 1]) for i in idx]

    def covers(self, t):
        """True if t is inside the stream and not inside a gap"""
        if len(self.t) < 2 or t < self.t[0] or t > self.t[-1]:
            return False
        i = np.searchsorted(self.t, t)
        i = min(max(i, 1), len(self.t) - 1)
        return self.t[i] - self.t[i - 1] <= self.max_gap


class FlightRecord:
    def __init__(self, source, flight_id, streams, provenance, quality):
        self.source = source              # e.g. 'IDF_DS SpeedyBee / INAV'
        self.flight_id = flight_id
        self.streams = streams            # dict name -> Stream
        self.provenance = provenance      # files, checksums, conversions applied
        self.quality = quality            # list of (level, text) found while importing

    @property
    def t0(self):
        return self.streams['telemetry'].t[0]

    @property
    def t1(self):
        return self.streams['telemetry'].t[-1]

    def state_at(self, t):
        """the recorded state at time t as a MsgState (interpolated between
        neighbouring telemetry samples). Returns (state, bridged_gap)."""
        s = self.streams['telemetry']
        k = lambda name: float(np.interp(t, s.t, s[name]))
        st = MsgState()
        st.north, st.east, st.altitude = k('north'), k('east'), k('altitude')
        st.phi, st.theta = k('phi'), k('theta')
        st.psi = float(np.arctan2(np.interp(t, s.t, np.sin(s['psi'])), np.interp(t, s.t, np.cos(s['psi']))))
        st.p, st.q, st.r = k('p'), k('q'), k('r')
        vn, ve, vd = k('v_north'), k('v_east'), k('v_down')
        st.Vg = float(np.hypot(vn, ve))
        st.chi = float(np.arctan2(ve, vn))
        st.gamma = float(np.arctan2(-vd, max(st.Vg, 1e-3)))
        st.wn, st.we = k('wind_north'), k('wind_east')
        # airspeed is not logged: this is ground velocity minus the autopilot's
        # own wind estimate (horizontal only), so it is a derived quantity
        st.Va = float(np.hypot(vn - st.wn, ve - st.we))
        return st, not s.covers(t)

    def reference_arrays(self):
        """all streams as plain arrays (for saving and for repeatability checks)"""
        out = {}
        for name, s in self.streams.items():
            out[f'{name}/t'] = s.t
            for c, v in s.columns.items():
                out[f'{name}/{c}'] = v
        return out

    def fingerprint(self):
        """SHA-256 of the converted data: identical imports give identical hashes"""
        h = hashlib.sha256()
        for key, v in sorted(self.reference_arrays().items()):
            h.update(key.encode())
            h.update(np.ascontiguousarray(v, dtype='<f8').tobytes())
        return h.hexdigest()

    def save(self, path):
        np.savez_compressed(path, **{k.replace('/', '__'): v for k, v in self.reference_arrays().items()},
                            fingerprint=np.array(self.fingerprint()))
