#include "include.h"
#include "SerialServo.h"
#include "math.h"

float input_main=0;
float input_01=0;
float input_02=0;
float input_03=0;

int id_main=4;
int id_01=1;
int id_02=2;
int id_03=3;

void setup() {
  Serial.begin(115200);
  delay(1000);
}

void loop() {

//底盘舵机转动
  int pos_main = LobotSerialServoReadPosition(Serial, id_main); //读取舵机实时位置
  Serial.println(id_main);
  Serial.println(pos_main);
  if(fabs(pos_main-input_main)>=10){
  LobotSerialServoMove(Serial, id_main, input_main, 1000);
  delay(1000);
  }
//舵机1转动
  int pos_01 = LobotSerialServoReadPosition(Serial, id_01); //读取舵机实时位置
  Serial.println(id_01);
  Serial.println(pos_01);
  if(fabs(pos_01-input_01)>=10){
  LobotSerialServoMove(Serial, id_01, input_01, 1000);
  delay(1000);
  }
//舵机2转动
  int pos_02 = LobotSerialServoReadPosition(Serial, id_02); //读取舵机实时位置
  Serial.println(id_02);
  Serial.println(pos_02);
  if(fabs(pos_02-input_02)>=10){
  LobotSerialServoMove(Serial, id_02, input_02, 1000);
  delay(1000);
  }
//舵机3转动
  int pos_03 = LobotSerialServoReadPosition(Serial, id_03); //读取舵机实时位置
  Serial.println(id_03);
  Serial.println(pos_03);
  if(fabs(pos_03-input_03)>=10){
  LobotSerialServoMove(Serial, id_03, input_03, 1000);
  delay(1000);
  }
}