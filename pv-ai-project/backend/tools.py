def pv_device_info(device_id: str) -> str:
    """查询光伏设备信息"""
    return f"设备 {device_id}：功率550W，效率22.5%，安装日期2025年"

def pv_fault_case(fault_code: str) -> str:
    """查询光伏故障案例"""
    return f"故障 {fault_code}：常见原因：逆变器过流，解决方案：检查线路"

tools = [pv_device_info, pv_fault_case]