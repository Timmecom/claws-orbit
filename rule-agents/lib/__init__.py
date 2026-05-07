"""
Orbit Wars agent helper library.

Organized into focused modules:
  - observation: parsing the raw obs dict into convenient structures
  - geometry: distance, angles, sun-crossing checks
  - physics: fleet speed, travel time, planet orbit prediction
  - threat: projecting where enemy fleets land, defensive scoring
  - targeting: value-based target selection, ships-needed computation

Import what you need, e.g.:
    from lib.geometry import crosses_sun, distance
    from lib.physics import fleet_speed, plan_send, SendPlan
    from lib.targeting import target_value, ships_needed
"""
