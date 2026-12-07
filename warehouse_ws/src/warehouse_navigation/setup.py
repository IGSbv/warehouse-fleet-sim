from setuptools import find_packages, setup

package_name = 'warehouse_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/navigation_stack.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Warehouse Robotics Team',
    maintainer_email='maintainer@example.com',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'warehouse_map_server = warehouse_navigation.map_server:main',
        'traffic_coordinator = warehouse_navigation.traffic_coordinator_node:main',
        'navigation_controller = warehouse_navigation.navigation_controller_node:main',
    ]},
)
