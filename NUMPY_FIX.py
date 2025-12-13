def forecast_future(df, models, feature_sets, mine_id, days_ahead=7):
    """Forecast weather for future days"""
    df_future = df.copy()
    last_date = df["date"].max()
    
    le = model_loader.efcap_encoders.get('mine_id')
    if le is None:
        raise ValueError("mine_id encoder not loaded")
    
    targets = ["rainfall_mm", "temperature_c", "humidity_pct", "wind_speed_kmh"]
    future_rows = []
    
    for i in range(days_ahead):
        next_date = last_date + timedelta(days=i+1)
        
        row = {
            "date": next_date,
            "mine_id": mine_id,
            "mine_id_enc": int(le.transform([mine_id])[0]), 
            "month": int(next_date.month),
            "week": int(next_date.isocalendar().week),
            "dayofyear": int(next_date.timetuple().tm_yday)
        }
        
        temp_df = pd.concat([df_future, pd.DataFrame([row])], ignore_index=True)
        
        for target in targets:
            temp_df = create_features(temp_df, target)
            
            pred_input = temp_df.iloc[-1:][feature_sets[target]]
            
            row[target] = float(models[target].predict(pred_input)[0])
        
        row['date'] = row['date'].strftime('%Y-%m-%d')
        row.pop('mine_id_enc', None)
        row.pop('month', None)
        row.pop('week', None)
        row.pop('dayofyear', None)
        
        future_rows.append(row)
    
    return future_rows
