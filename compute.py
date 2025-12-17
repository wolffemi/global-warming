import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from dataclasses import dataclass

# conversion constant
KELVIN_TO_CELSIUS = 273.15

@dataclass
class PointOnEarth:
    latitude: float
    longitude: float
    day: int
    hour: float
    albedo: float

    def compute_solar_position(self):
        # Simplified solar position calculation
        declination = 23.45 * np.sin(np.radians((360/365) * (self.day - 81)))
        time_correction = 4 * (self.longitude - 15 * round(self.longitude / 15)) + 60 * (self.hour - 12)
        solar_time = self.hour + time_correction / 60
        hour_angle = 15 * (solar_time - 12)
        
        latitude_rad = np.radians(self.latitude)
        declination_rad = np.radians(declination)
        hour_angle_rad = np.radians(hour_angle)

        altitude = np.arcsin(np.sin(latitude_rad) * np.sin(declination_rad) +
                             np.cos(latitude_rad) * np.cos(declination_rad) * np.cos(hour_angle_rad))
        
        azimuth = np.arctan2(-np.sin(hour_angle_rad),
                             (np.tan(declination_rad) * np.cos(latitude_rad) -
                              np.sin(latitude_rad) * np.cos(hour_angle_rad)))

        altitude_deg = np.degrees(altitude)
        azimuth_deg = (np.degrees(azimuth) + 360) % 360

        return altitude_deg, azimuth_deg
    
    def solar_irradiance_infrared(self, f_ir=0.45, transmittance=1.0, apply_albedo=False):
        altitude, _ = self.compute_solar_position()
        if altitude <= 0:
            return 0.0
        # S0 * sin(alt) gives global horizontal irradiance at TOA projected to horizontal
        ghi_toa = 1361.0 * np.sin(np.radians(altitude))
        # If transmittance is provided as None, compute a simple air‑mass based transmittance
        if transmittance is None:
            # approximate relative air mass (Kasten & Young approximation could be used, but keep simple)
            m = 1.0 / max(0.01, np.sin(np.radians(altitude)))
            m = np.clip(m, 1.0, 40.0)
            # empirical simple broadband extinction coefficient -> transmittance
            transmittance = float(np.exp(-0.14 * m))
        # apply simple atmospheric transmittance (0..1)
        ghi_surface = ghi_toa * np.clip(transmittance, 0.0, 1.0)
        # fraction in infrared (approximate)
        ir_down = ghi_surface * f_ir
        # if you want absorbed IR at surface, account for albedo (optional)
        if apply_albedo:
            ir_down *= (1.0 - self.albedo)
        return max(0.0, ir_down)
    
    def apply_green_house_effect(self, ir_down, ghg_concentration, c0=280.0):
        """
        Improved simple greenhouse proxy using logarithmic CO2 forcing.

        - Compute radiative forcing using ΔF = 5.35 * ln(C/C0) (W/m²)
        - Add the forcing to the upward IR budget as a simple proxy for trapped energy.
        """
        # base upwelling IR assumed proportional to downwelling shortwave-derived IR
        base_ir_up = ir_down * 0.9
        # guard against non-positive concentrations
        if ghg_concentration <= 0:
            forcing = 0.0
        else:
            forcing = 5.35 * np.log(max(ghg_concentration, 1e-6) / c0)
        # treat forcing as additional retained W/m2 (simple proxy)
        ir_up_enhanced = base_ir_up + forcing
        return ir_up_enhanced
    
    def calc_temprature_equilibrium(self, ghg_concentration):
        # compute downwelling IR from solar geometry; let function estimate atmospheric transmittance
        ir_down = self.solar_irradiance_infrared(f_ir=0.45, transmittance=None, apply_albedo=True)
        ir_up = self.apply_green_house_effect(ir_down, ghg_concentration)
        # Simplified equilibrium temperature calculation using Stefan-Boltzmann
        sigma = 5.67e-8  # Stefan-Boltzmann constant
        # ensure non-negative flux for root calculation
        net_flux = max(0.0, ir_down + ir_up)
        temp_equilibrium = (net_flux / (4.0 * sigma)) ** 0.25 - KELVIN_TO_CELSIUS  # in Celsius
        return temp_equilibrium

class EarthSimulation:
    def __init__(self, ghg_concentration):
        self.ghg_concentration = ghg_concentration

    def plot_temperature_map(self, day, hour):
        lats = np.linspace(-90, 90, 180)
        lons = np.linspace(-180, 180, 360)
        temp_map = np.zeros((len(lats), len(lons)))

        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                point = PointOnEarth(latitude=lat, longitude=lon, day=day, hour=hour, albedo=0.3)
                temp_map[i, j] = point.calc_temprature_equilibrium(self.ghg_concentration)

        plt.figure(figsize=(12, 6))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_global()
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        # Use wider levels and allow contourf to color out-of-range values
        levels = np.linspace(-100, 50, 31)
        temp_plot = ax.contourf(
            lons,
            lats,
            temp_map,
            levels=levels,
            cmap='coolwarm',
            transform=ccrs.PlateCarree(),
            extend='both'
        )
        plt.colorbar(temp_plot, orientation='horizontal', pad=0.05, label='Equilibrium Temperature (°C)', extend='both')
        plt.title(f'Equilibrium Temperature Map on Day {day}, Hour {hour} with GHG Concentration {self.ghg_concentration} ppm')
        plt.show()
