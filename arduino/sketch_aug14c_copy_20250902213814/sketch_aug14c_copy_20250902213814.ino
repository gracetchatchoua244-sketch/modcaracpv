#include <LiquidCrystal.h>

LiquidCrystal lcd(13, 12, 11, 10, 9, 8);
const int voltageSensorPin = A1; 
const int currentSensorPin = A0; 

const float R1 = 4700.0;
const float R2 = 1000.0; 

const float ACS_OFFSET = 2.5; 
const float ACS_SENSITIVITY = 0.185; 

void setup() {
  Serial.begin(9600);
  lcd.begin(16, 2);
  
  lcd.print("Systeme Solaire");
  lcd.setCursor(0, 1);
  lcd.print("Initialisation...");
  delay(20);
  
  Serial.println("Tension (V),Courant (A),Puissance (W)");
}

void loop() {
  int sensorValueVoltage = analogRead(voltageSensorPin);
  float pinVoltage = sensorValueVoltage * (5.0 / 1023.0);
  float solarVoltage = pinVoltage * ((R2 + R1) / R2);
  int sensorValueCurrent = analogRead(currentSensorPin);
  float sensorVoltage = sensorValueCurrent * (5.0 / 1023.0);
  float solarCurrent = (sensorVoltage - ACS_OFFSET) / ACS_SENSITIVITY;

  if (solarCurrent < 0) {
    solarCurrent = 0.0;
  }

  float solarPower = solarVoltage * solarCurrent;
  lcd.clear();
  lcd.setCursor(0, 0); 
  lcd.print("V:");
  lcd.print(solarVoltage, 2); 
  lcd.print("V ");
  
  lcd.print(" I:");
  lcd.print(solarCurrent, 2); 
  lcd.print("A");
  
  lcd.setCursor(0, 1); 
  lcd.print("P:");
  lcd.print(solarPower, 2); 
  lcd.print("W");

  Serial.print(solarVoltage);
  Serial.print(";");
  Serial.print(solarCurrent);
  Serial.print(";");
  Serial.println(solarPower);

  
  delay(20);
}