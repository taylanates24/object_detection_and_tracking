import numpy as np
from numpy import dot
from scipy.linalg import block_diag, inv


class Tracker:
    F: np.ndarray
    H: np.ndarray
    Q_comp_mat: np.ndarray

    def __init__(  # noqa: PLR0913 -- becomes a config object in the rewrite
        self,
        id: int = 0,
        box: list[float] | None = None,
        hits: int = 0,
        no_losses: int = 0,
        label: int | None = None,
        score: float | None = None,
        x_state: np.ndarray | None = None,
        dt: float = 1.0,
        F: np.ndarray | None = None,
        H: np.ndarray | None = None,
        L: float = 10.0,
        Q_comp_mat: np.ndarray | None = None,
        R_scalar: float = 1.0,
    ) -> None:
        """The Kalman Filter class.

        Args:
            id (int, optional): ID of tracker object. Defaults to 0.
            box (list[float], optional): Bounding box of tracker object. Defaults to [].
            hits (int, optional): The number of showing up of a tracker. Defaults to 0.
            no_losses (int, optional): The number of show up of a tracker
                without a matched detection box. Defaults to 0.
            label (int, optional): Label of the tracked object. Defaults to None.
            score (float, optional): Confidence score of tracker object.
                Defaults to None.
            x_state (np.ndarray, optional): The x state. Defaults to None.
            dt (float, optional): Time step. Defaults to 1.0.
            F (np.ndarray, optional): The process matrix. Defaults to None.
            H (np.ndarray, optional): The measurement matrix. Defaults to None.
            L (float, optional): The state covariance value. Defaults to 10.0.
            Q_comp_mat (np.ndarray, optional): Process covariance unit.
                Defaults to None.
            R_scalar (float, optional): The measurement covariance unit.
                Defaults to 1.0.
        """
        self.id = id
        self.box: list[float] = [] if box is None else box
        self.hits = hits
        self.no_losses = no_losses
        self.label = label
        self.score = score

        self.x_state: np.ndarray = np.empty(0) if x_state is None else x_state
        self.dt = dt

        if F is not None:
            self.F = F
        else:
            self.F = np.array(
                [
                    [1, self.dt, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, self.dt, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, self.dt, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, self.dt],
                    [0, 0, 0, 0, 0, 0, 0, 1],
                ]
            )

        if H is not None:
            self.H = H
        else:
            self.H = np.array(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                ]
            )

        self.L = L
        self.P = np.diag(self.L * np.ones(8))

        if Q_comp_mat is not None:
            self.Q_comp_mat = Q_comp_mat
        else:
            self.Q_comp_mat = np.array(
                [[self.dt**4 / 4.0, self.dt**3 / 2.0], [self.dt**3 / 2.0, self.dt**2]]
            )

        self.Q = block_diag(
            self.Q_comp_mat, self.Q_comp_mat, self.Q_comp_mat, self.Q_comp_mat
        )

        self.R_scaler = R_scalar
        self.R_diag_array = self.R_scaler * np.array([self.L, self.L, self.L, self.L])
        self.R = np.diag(self.R_diag_array)

    def update_R(self) -> None:
        """Updates the measurement covariance, R."""

        R_diag_array = self.R_scaler * np.array([self.L, self.L, self.L, self.L])
        self.R = np.diag(R_diag_array)

    def prediction_and_update(self, z: np.ndarray) -> None:
        """Implements prediction and update phases of the Kalman Filter.

        Args:
            z (np.ndarray): The bounding box comes from the detector.
        """

        self.x_state = dot(self.F, self.x_state)
        self.P = dot(self.F, self.P).dot(self.F.T) + self.Q

        S = dot(self.H, self.P).dot(self.H.T) + self.R
        K = dot(self.P, self.H.T).dot(inv(S))
        y = z - dot(self.H, self.x_state)
        self.x_state += dot(K, y)
        self.P = self.P - dot(K, self.H).dot(self.P)

    def predict_only(self) -> None:
        """Implements the prediction phase of the Kalman Filter."""

        self.x_state = dot(self.F, self.x_state)
        self.P = dot(self.F, self.P).dot(self.F.T) + self.Q
