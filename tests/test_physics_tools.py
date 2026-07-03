"""Tests for the basic physics formula tools."""

from ai_tutor.tools.physics.tools import (
    kinematics_final_velocity,
    kinetic_energy,
    ohms_law,
    potential_energy,
)


class TestKinematicsFinalVelocity:
    def test_basic_case(self):
        assert (
            kinematics_final_velocity.invoke(
                {"initial_velocity": 0, "acceleration": 9.8, "time": 5}
            )
            == "49"
        )

    def test_negative_time_rejected(self):
        assert kinematics_final_velocity.invoke(
            {"initial_velocity": 0, "acceleration": 1, "time": -1}
        ).startswith("Error:")


class TestKineticEnergy:
    def test_basic_case(self):
        assert kinetic_energy.invoke({"mass": 2, "velocity": 3}) == "9"

    def test_negative_mass_rejected(self):
        assert kinetic_energy.invoke({"mass": -1, "velocity": 3}).startswith("Error:")


class TestOhmsLaw:
    def test_solves_for_current(self):
        assert ohms_law.invoke({"voltage": 12, "resistance": 4}) == "current = 3"

    def test_solves_for_voltage(self):
        assert ohms_law.invoke({"current": 3, "resistance": 4}) == "voltage = 12"

    def test_solves_for_resistance(self):
        assert ohms_law.invoke({"voltage": 12, "current": 3}) == "resistance = 4"

    def test_all_three_provided_rejected(self):
        assert ohms_law.invoke({"voltage": 12, "current": 3, "resistance": 4}).startswith("Error:")

    def test_zero_resistance_for_current_rejected(self):
        assert ohms_law.invoke({"voltage": 12, "resistance": 0}).startswith("Error:")


class TestPotentialEnergy:
    def test_default_gravity(self):
        assert potential_energy.invoke({"mass": 2, "height": 10}) == "196.133"

    def test_custom_gravity(self):
        assert potential_energy.invoke({"mass": 2, "height": 10, "gravity": 10}) == "200"

    def test_negative_mass_rejected(self):
        assert potential_energy.invoke({"mass": -1, "height": 10}).startswith("Error:")
