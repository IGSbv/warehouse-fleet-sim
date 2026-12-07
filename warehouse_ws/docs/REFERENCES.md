# Design References and Provenance

All robot and scene geometry in this project is original, generated from local
dimensions, and uses no copied third-party meshes or source files. The following
projects were reviewed as architectural references:

- [Linorobot2](https://github.com/linorobot/linorobot2): parameterized ROS robot
  description and namespaced mobile-base organization.
- [Jackal](https://github.com/jackal/jackal): mature mobile-robot package
  separation and simulation-oriented description conventions.
- [Neobotix neo_mpo_500-2](https://github.com/neobotix/neo_mpo_500-2): industrial
  AMR packaging and sensor placement reference. The MPO-500 is omnidirectional;
  it was not used as the differential-drive model.
- [AWS RoboMaker Small Warehouse World](https://github.com/aws-robotics/aws-robomaker-small-warehouse-world):
  warehouse zoning and the visual-versus-collision-proxy pattern.
- [Clearpath CPR Gazebo](https://github.com/clearpathrobotics/cpr_gazebo): stable
  simulation-world organization and obstacle-course conventions.
- [OpenUSD transform documentation](https://openusd.org/dev/api/class_usd_geom_xformable.html):
  transform operation ordering used by the verified USD scene generator.

Referencing these repositories does not imply compatibility certification or
endorsement by their maintainers. Their respective licenses continue to govern
their own code and assets; none are vendored here.
