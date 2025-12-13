# Dataset Processor for Mining AI RAG System
"""
Converts MySQL database records into text suitable for embedding.
Handles all 8 mining datasets with specific formatting for each table.
"""

import mysql.connector
from mysql.connector import Error
from typing import List, Dict, Any, Optional, Generator
from datetime import datetime, date

from rag_config import MYSQL_CONFIG, DATASET_TABLES


class DatasetProcessor:
    """
    Processes mining datasets from MySQL and converts them to 
    text format suitable for RAG embedding.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize with MySQL connection config."""
        self.config = config or MYSQL_CONFIG
        self.conn = None
    
    def _connect(self):
        """Establish MySQL connection."""
        if self.conn is None or not self.conn.is_connected():
            self.conn = mysql.connector.connect(**self.config)
    
    def _close(self):
        """Close MySQL connection."""
        if self.conn and self.conn.is_connected():
            self.conn.close()
            self.conn = None
    
    def _serialize_value(self, value: Any) -> str:
        """Convert any value to string format."""
        if value is None:
            return ""
        if isinstance(value, (datetime, date)):
            return value.strftime("%Y-%m-%d")
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)
    
    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        """Safely convert value to float, returning default if None or invalid."""
        if value is None:
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default
    
    def _safe_int(self, value: Any, default: int = 0) -> int:
        """Safely convert value to int, returning default if None or invalid."""
        if value is None:
            return default
        try:
            return int(value)
        except (ValueError, TypeError):
            return default
    
    def _safe_str(self, value: Any, default: str = "N/A") -> str:
        """Safely convert value to string, returning default if None."""
        if value is None:
            return default
        return str(value)
    
    # =========================================================================
    # Table-specific text conversion methods
    # =========================================================================
    
    def process_weather_data(self, record: Dict) -> str:
        """Convert weather_data record to text."""
        return (
            f"Data Cuaca {self._safe_str(record.get('mine_id'))} "
            f"tanggal {self._serialize_value(record.get('date'))}. "
            f"Curah hujan {self._safe_float(record.get('rainfall_mm')):.1f}mm, "
            f"suhu {self._safe_float(record.get('temperature_c')):.1f}°C, "
            f"kelembapan {self._safe_float(record.get('humidity_pct')):.0f}%, "
            f"kecepatan angin {self._safe_float(record.get('wind_speed_kmh')):.1f}km/h. "
            f"Kondisi: {self._safe_str(record.get('remark'))}."
        )
    
    def process_equipment_inventory(self, record: Dict) -> str:
        """Convert equipment_inventory record to text."""
        return (
            f"Alat berat {self._safe_str(record.get('equipment_id'))} "
            f"di {self._safe_str(record.get('mine_id'))}. "
            f"Tipe: {self._safe_str(record.get('equipment_type'))}, "
            f"Merk: {self._safe_str(record.get('brand'))} {self._safe_str(record.get('model'))}. "
            f"Kapasitas dasar: {self._safe_float(record.get('base_capacity_ton')):.0f} ton. "
            f"Maintenance terakhir: {self._serialize_value(record.get('last_maintenance'))}. "
            f"Operator: {self._safe_str(record.get('operator_id'))}."
        )
    
    def process_mine_master(self, record: Dict) -> str:
        """Convert mine_master record to text."""
        return (
            f"Tambang {self._safe_str(record.get('mine_name'))} ({self._safe_str(record.get('mine_id'))}). "
            f"Lokasi: {self._safe_str(record.get('location'))}, {self._safe_str(record.get('region'))}. "
            f"Mulai operasi: {self._serialize_value(record.get('start_date'))}. "
            f"Status: {self._safe_str(record.get('status'))}. "
            f"Catatan: {self._safe_str(record.get('remarks'))}."
        )
    
    def process_production_constraints(self, record: Dict) -> str:
        """Convert production_constraints record to text."""
        return (
            f"Kendala produksi {self._safe_str(record.get('constraint_id'))} "
            f"di {self._safe_str(record.get('mine_id'))} {self._safe_str(record.get('equipment_id'))}. "
            f"Minggu {self._serialize_value(record.get('week_start'))}. "
            f"Tipe kendala: {self._safe_str(record.get('constraint_type'))}. "
            f"Kapasitas: {self._safe_float(record.get('capacity_value')):.0f} {self._safe_str(record.get('unit'), '')}. "
            f"Catatan: {self._safe_str(record.get('remarks'))}."
        )
    
    def process_effective_capacity(self, record: Dict) -> str:
        """Convert effective_capacity record to text."""
        return (
            f"Kapasitas efektif {self._safe_str(record.get('effcap_id'))} "
            f"di {self._safe_str(record.get('mine_id'))} {self._safe_str(record.get('equipment_id'))}. "
            f"Minggu {self._serialize_value(record.get('week_start'))}. "
            f"Jarak: {self._safe_float(record.get('distance_km')):.1f}km. "
            f"Kondisi jalan: {self._safe_str(record.get('road_condition'))}, "
            f"cuaca: {self._safe_str(record.get('weather_condition'))}. "
            f"Availability: {self._safe_float(record.get('availability_pct')):.0f}%. "
            f"Kapasitas: {self._safe_float(record.get('effective_capacity_ton_day')):.0f} ton/hari. "
            f"Status: {self._safe_str(record.get('remark'))}."
        )
    
    def process_production_plan(self, record: Dict) -> str:
        """Convert production_plan record to text."""
        planned = self._safe_float(record.get('planned_output_ton'))
        actual = self._safe_float(record.get('actual_output_ton'))
        variance = self._safe_float(record.get('target_variance_pct'))
        
        return (
            f"Rencana produksi {self._safe_str(record.get('plan_id'))} "
            f"{self._safe_str(record.get('mine_id'))} minggu {self._serialize_value(record.get('week_start'))}. "
            f"Target: {planned:.0f} ton, aktual: {actual:.0f} ton. "
            f"Varians: {variance:+.1f}%. "
            f"Status: {self._safe_str(record.get('status'))}."
        )
    
    def process_road_condition(self, record: Dict) -> str:
        """Convert road_condition record to text."""
        return (
            f"Kondisi jalan di {self._safe_str(record.get('mine_id'))}. "
            f"Segmen: {self._safe_str(record.get('road_segment'))}. "
            f"Kondisi: {self._safe_str(record.get('condition'))}. "
            f"Tanggal update: {self._serialize_value(record.get('update_date'))}."
        )
    
    def process_shipping_schedule(self, record: Dict) -> str:
        """Convert shipping_schedule record to text."""
        return (
            f"Jadwal pengiriman dari {self._safe_str(record.get('mine_id'))} "
            f"ke {self._safe_str(record.get('destination'))}. "
            f"Tanggal: {self._serialize_value(record.get('ship_date'))}. "
            f"Volume: {self._safe_float(record.get('volume_ton')):.0f} ton. "
            f"Status: {self._safe_str(record.get('status'))}."
        )
    
    # =========================================================================
    # Generic processing method
    # =========================================================================
    
    def process_record(self, table_name: str, record: Dict) -> str:
        """
        Convert a record from any table to text.
        
        Args:
            table_name: Name of source table
            record: Database record as dict
            
        Returns:
            Text representation suitable for embedding
        """
        processors = {
            "weather_data": self.process_weather_data,
            "equipment_inventory": self.process_equipment_inventory,
            "mine_master": self.process_mine_master,
            "production_constraints": self.process_production_constraints,
            "effective_capacity": self.process_effective_capacity,
            "production_plan": self.process_production_plan,
            "road_condition": self.process_road_condition,
            "shipping_schedule": self.process_shipping_schedule
        }
        
        processor = processors.get(table_name)
        if processor:
            return processor(record)
        
        # Fallback: generic conversion
        parts = [f"[{table_name}]"]
        for key, value in record.items():
            if value is not None:
                parts.append(f"{key}: {self._serialize_value(value)}")
        return " | ".join(parts)
    
    # =========================================================================
    # Batch processing methods
    # =========================================================================
    
    def fetch_table_records(self, table_name: str, 
                            limit: Optional[int] = None
                            ) -> List[Dict]:
        """
        Fetch all records from a table.
        
        Args:
            table_name: Name of table
            limit: Optional limit on number of records
            
        Returns:
            List of records as dicts
        """
        self._connect()
        cursor = self.conn.cursor(dictionary=True)
        
        query = f"SELECT * FROM {table_name}"
        if limit:
            query += f" LIMIT {limit}"
        
        try:
            cursor.execute(query)
            return cursor.fetchall()
        except Error as e:
            print(f"Error fetching {table_name}: {e}")
            return []
        finally:
            cursor.close()
    
    def process_table(self, table_name: str, 
                      limit: Optional[int] = None
                      ) -> Generator[Dict, None, None]:
        """
        Process all records from a table.
        
        Args:
            table_name: Name of table
            limit: Optional limit
            
        Yields:
            Dict with record_id, text, and original record
        """
        # Get table config
        table_config = None
        for config in DATASET_TABLES:
            if config["name"] == table_name:
                table_config = config
                break
        
        if table_config is None:
            print(f"Unknown table: {table_name}")
            return
        
        primary_key = table_config.get("primary_key", "id")
        records = self.fetch_table_records(table_name, limit)
        
        for i, record in enumerate(records):
            record_id = str(record.get(primary_key, i))
            text = self.process_record(table_name, record)
            
            yield {
                "table_name": table_name,
                "record_id": record_id,
                "text": text,
                "record": record
            }
    
    def get_table_stats(self) -> Dict[str, int]:
        """Get record count for each table."""
        self._connect()
        cursor = self.conn.cursor()
        
        stats = {}
        for config in DATASET_TABLES:
            table_name = config["name"]
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                count = cursor.fetchone()[0]
                stats[table_name] = count
            except Error as e:
                stats[table_name] = -1
                print(f"Error counting {table_name}: {e}")
        
        cursor.close()
        return stats
    
    def close(self):
        """Close database connection."""
        self._close()


# Singleton
_processor_instance: Optional[DatasetProcessor] = None


def get_processor() -> DatasetProcessor:
    """Get or create singleton processor."""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = DatasetProcessor()
    return _processor_instance


if __name__ == "__main__":
    # Test the processor
    processor = get_processor()
    
    print("Dataset Processor Test")
    print("=" * 60)
    
    # Get stats
    stats = processor.get_table_stats()
    print("\nTable Statistics:")
    for table, count in stats.items():
        print(f"  {table}: {count} records")
    
    # Sample processing
    print("\nSample Text Conversions:")
    for config in DATASET_TABLES[:3]:
        table = config["name"]
        print(f"\n[{table}]")
        for item in processor.process_table(table, limit=2):
            print(f"  ID: {item['record_id']}")
            print(f"  Text: {item['text'][:100]}...")
    
    processor.close()
    print("\nProcessor test complete!")
