from setuptools import find_packages, setup

package_name = 'warehouse_fleet_manager'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/fleet_manager.launch.py']),
        ('share/' + package_name + '/config', ['config/fleet_manager.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Warehouse Robotics Team',
    maintainer_email='maintainer@example.com',
    description='Central task allocator for a warehouse robot fleet.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'fleet_manager = warehouse_fleet_manager.fleet_manager_node:main',
            'status_simulator = warehouse_fleet_manager.status_simulator_node:main',
        ],
    },
)
