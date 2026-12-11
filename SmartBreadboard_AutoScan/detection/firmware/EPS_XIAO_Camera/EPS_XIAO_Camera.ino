// EPS Smart Breadboard — XIAO ESP32-S3 Sense, USB snapshot firmware.
// Requires an Espressif Arduino ESP32 core with esp_camera.h and USB CDC On Boot enabled.
// GPIO assignments: Seeed XIAO ESP32-S3 Sense Pin Multiplexing documentation.
// No Wi-Fi, SD card, microphone or network access. Connect only one serial client.
#include <Arduino.h>
#include "esp_camera.h"
#include "sensor.h"
#include "ESP32_OV5640_AF.h"

static bool ready = false;
static char command[32];
static size_t used = 0;
static bool overflow = false;
static uint16_t sensorPID = 0;
static bool settingsChanged = false;
static OV5640 af;
static bool afReady=false;
static bool afActive=false;
static int snapshotQuality=7, previewQuality=19;
static framesize_t currentSize=FRAMESIZE_QSXGA;
static const framesize_t previewSize=FRAMESIZE_VGA;
static const framesize_t captureSize=FRAMESIZE_UXGA;
static const unsigned long writeTimeoutMs = 15000;

static uint32_t checksum(const uint8_t *p, size_t n) {
  uint32_t c = 0xffffffffUL;
  for (size_t i=0;i<n;i++) {
    c ^= p[i];
    for(int k=0;k<8;k++) c = (c >> 1) ^ (0xedb88320UL & (0UL - (c & 1UL)));
  }
  return ~c;
}
static bool writeAll(const uint8_t* p, size_t n) {
  unsigned long lastProgress=millis();
  while (n) {
    if (!Serial) return false;
    size_t chunk = n > 4096 ? 4096 : n;
    size_t sent = Serial.write(p,chunk);
    if(sent){p+=sent;n-=sent;lastProgress=millis();}
    else {if(millis()-lastProgress>writeTimeoutMs) return false;delay(1);}
  }
  return true;
}
static bool sizeMode(framesize_t size, int quality) {
  sensor_t* s=esp_camera_sensor_get();
  if(!s) return false;
  if(currentSize!=size){
    if(s->set_framesize(s,size)!=0) return false;
    currentSize=size; settingsChanged=true;
  }
  if(s->status.quality!=quality){
    if(s->set_quality(s,quality)!=0) return false;
    settingsChanged=true;
  }
  return true;
}
static void capture(bool preview,bool high) {

  if(!ready){Serial.println("EPSERR camera_not_ready");return;}
  if(high && sensorPID!=OV5640_PID){Serial.println("EPSERR 5MP_requires_OV5640");return;}
  if(!sizeMode(preview?previewSize:(high?FRAMESIZE_QSXGA:captureSize),preview?previewQuality:snapshotQuality)){
    Serial.println("EPSERR resolution_change_failed");return;
  }
  // Discard frames queued before a sensor setting change.
  if(settingsChanged){
    for(int i=0;i<3;i++){
      camera_fb_t* old=esp_camera_fb_get();
      if(old)esp_camera_fb_return(old);
      delay(10);
    }
    settingsChanged=false;
  }
  camera_fb_t *fb=esp_camera_fb_get();
  if(!fb){Serial.println("EPSERR capture_failed");return;}
  unsigned wantW=preview?640:(high?2560:1600), wantH=preview?480:(high?1920:1200);
  if(fb->width!=wantW || fb->height!=wantH){
    esp_camera_fb_return(fb); settingsChanged=true;
    Serial.println("EPSERR stale_resolution_frame");return;
  }
  if(fb->format!=PIXFORMAT_JPEG || fb->len<4 || fb->len>4000000 ||
     fb->buf[0]!=0xff || fb->buf[1]!=0xd8 || fb->buf[fb->len-2]!=0xff || fb->buf[fb->len-1]!=0xd9){
    esp_camera_fb_return(fb);Serial.println("EPSERR invalid_jpeg");return;
  }
  uint32_t crc=checksum(fb->buf,fb->len);
  char header[96];
  int len=snprintf(header,sizeof(header),"EPSJPEG 1 %lu %u %u %08lx\n",
      (unsigned long)fb->len,(unsigned)fb->width,(unsigned)fb->height,(unsigned long)crc);
  if(len>0 && len<(int)sizeof(header) && writeAll((uint8_t*)header,(size_t)len))
    writeAll(fb->buf,fb->len);
  esp_camera_fb_return(fb);
}
// All controls use the Espressif esp32-camera sensor interface. Read back the
// driver's status (not a direct measurement of auto exposure/gain).
static void getControls() {
  sensor_t* s=ready?esp_camera_sensor_get():nullptr;
  if(!s){Serial.println("EPSERR camera_not_ready");return;}
  Serial.printf("EPSCTRL 1 brightness=%d contrast=%d saturation=%d sharpness=%d ae_level=%d awb=%d awb_gain=%d wb_mode=%d aec=%d aec_value=%d agc=%d agc_gain=%d denoise=%d lenc=%d raw_gma=%d bpc=%d wpc=%d hmirror=%d vflip=%d jpeg_quality=%d preview_quality=%d\n",
    s->status.brightness,s->status.contrast,s->status.saturation,s->status.sharpness,
    s->status.ae_level,s->status.awb,s->status.awb_gain,s->status.wb_mode,
    s->status.aec,s->status.aec_value,s->status.agc,s->status.agc_gain,
    s->status.denoise,s->status.lenc,s->status.raw_gma,s->status.bpc,s->status.wpc,s->status.hmirror,s->status.vflip,snapshotQuality,previewQuality);
}
static void setControl(const char* args) {
  sensor_t* s=ready?esp_camera_sensor_get():nullptr;
  if(!s){Serial.println("EPSERR camera_not_ready");return;}
  char key[16], extra;
  int v=0, actual=0, rc=-1;
  if(sscanf(args,"%15s %d %c",key,&v,&extra)!=2){
    Serial.println("EPSERR invalid_control");return;
  }
  // Check the supported range before touching the camera.
#define EPS_CONTROL(NAME, LOW, HIGH, SETTER, STATUS) \
  if(!strcmp(key,NAME)){ \
    if(v<(LOW)||v>(HIGH)){Serial.println("EPSERR control_range");return;} \
    if(!s->SETTER){Serial.println("EPSERR control_unsupported");return;} \
    rc=s->SETTER(s,v);actual=s->status.STATUS; \
  } else
  EPS_CONTROL("brightness",-2,2,set_brightness,brightness)
  EPS_CONTROL("contrast",-2,2,set_contrast,contrast)
  EPS_CONTROL("saturation",-2,2,set_saturation,saturation)
  EPS_CONTROL("sharpness",-2,2,set_sharpness,sharpness)
  EPS_CONTROL("ae_level",-2,2,set_ae_level,ae_level)
  EPS_CONTROL("awb",0,1,set_whitebal,awb)
  EPS_CONTROL("awb_gain",0,1,set_awb_gain,awb_gain)
  EPS_CONTROL("wb_mode",0,4,set_wb_mode,wb_mode)
  EPS_CONTROL("aec",0,1,set_exposure_ctrl,aec)
  EPS_CONTROL("aec_value",0,1200,set_aec_value,aec_value)
  EPS_CONTROL("agc",0,1,set_gain_ctrl,agc)
  EPS_CONTROL("agc_gain",0,30,set_agc_gain,agc_gain)
  EPS_CONTROL("denoise",0,4,set_denoise,denoise)
  EPS_CONTROL("lenc",0,1,set_lenc,lenc)
  EPS_CONTROL("raw_gma",0,1,set_raw_gma,raw_gma)
  EPS_CONTROL("bpc",0,1,set_bpc,bpc)
  EPS_CONTROL("wpc",0,1,set_wpc,wpc)
  EPS_CONTROL("hmirror",0,1,set_hmirror,hmirror)
  EPS_CONTROL("vflip",0,1,set_vflip,vflip)
  if(!strcmp(key,"jpeg_quality")||!strcmp(key,"preview_quality")){
    if(v<5||v>30){Serial.println("EPSERR control_range");return;}
    if(!strcmp(key,"jpeg_quality")) snapshotQuality=v; else previewQuality=v;
    rc=0;actual=v;
  } else {Serial.println("EPSERR unknown_control");return;}
#undef EPS_CONTROL
  // Even if a driver reports a failure, part of a register write may have happened.
  settingsChanged=true;
  if(rc!=0){Serial.println("EPSERR control_unsupported");return;}
  Serial.printf("EPSACK 1 %s %d\n",key,actual);
}
// Seeed recommends running the OV5640 lens AF at high resolution.
static void focusCamera(bool waitForFocus=true){
  if(!ready){Serial.println("EPSERR camera_not_ready");return;}
  sensor_t* s=esp_camera_sensor_get();
  if(!s || sensorPID!=OV5640_PID){Serial.println("EPSERR autofocus_requires_OV5640");return;}
  // Start at high resolution once; subsequent background status queries do not
  // change resolution or interrupt preview. Explicit AF can still refocus.
  if(!waitForFocus && afActive){
    Serial.printf("EPSFOCUS 1 status=0x%02x continuous=1\n",af.getFWStatus());return;
  }
  if(!sizeMode(FRAMESIZE_QSXGA,snapshotQuality)){Serial.println("EPSERR resolution_change_failed");return;}
  for(int i=0;i<3;i++){camera_fb_t* f=esp_camera_fb_get();if(f)esp_camera_fb_return(f);delay(30);}
  if(!afReady){
    if(!af.start(s) || af.focusInit()!=0){Serial.println("EPSERR autofocus_firmware_failed");return;}
    afReady=true;
  }
  if(af.autoFocusMode()!=0){Serial.println("EPSERR autofocus_command_failed");return;}
  unsigned long start=millis();
  uint8_t state=af.getFWStatus();
  while(waitForFocus && state!=FW_STATUS_S_FOCUSED && millis()-start<5000){
    camera_fb_t* f=esp_camera_fb_get();if(f)esp_camera_fb_return(f);
    delay(60);state=af.getFWStatus();
  }
  // Leave continuous autofocus running. Only AFOFF explicitly pauses it.
  afActive=true;
  settingsChanged=true;
  Serial.printf("EPSFOCUS 1 status=0x%02x focused=%u continuous=%u\n",state,
       state==FW_STATUS_S_FOCUSED?1:0,afActive?1:0);
}
static void runCommand(const char* cmd) {
  if(!strcmp(cmd,"PING")) Serial.println("EPSPONG 1");
  else if(!strcmp(cmd,"INFO")) Serial.printf("EPSINFO 1 ready=%u pid=0x%04x psram=%lu size=1600x1200 preview=640x480 high=2560x1920 protocol=4\n",
    ready?1:0,sensorPID,(unsigned long)ESP.getPsramSize());
  else if(!strcmp(cmd,"CAP")) capture(false,false);
  else if(!strcmp(cmd,"CAP5")) capture(false,true);
  else if(!strcmp(cmd,"PREV")) capture(true,false);
  else if(!strcmp(cmd,"AF")||!strcmp(cmd,"AFON")) focusCamera();
  else if(!strcmp(cmd,"AFSTART")) focusCamera(false);
  else if(!strcmp(cmd,"AFOFF")){
    sensor_t* s=esp_camera_sensor_get();
    if(!afReady || !s){afActive=false;Serial.println("EPSFOCUS 1 continuous=0");}
    else if(s->set_reg(s,OV5640_CMD_MAIN,0xff,0x06)!=0) Serial.println("EPSERR autofocus_command_failed");
    else {afActive=false;Serial.println("EPSFOCUS 1 continuous=0");}
  }
  else if(!strcmp(cmd,"AFSTATUS")) Serial.printf("EPSFOCUS 1 continuous=%u status=0x%02x\n",afActive?1:0,afReady?af.getFWStatus():0);
  else if(!strcmp(cmd,"GETCTRL")) getControls();
  else if(!strncmp(cmd,"SET ",4)) setControl(cmd+4);
  else Serial.println("EPSERR unknown_command");
}
void setup() {
  Serial.begin(115200);
  delay(500);
  if(!psramFound()){Serial.println("EPSERR enable_PSRAM_and_reset");return;}
  camera_config_t c={};
  c.ledc_channel=LEDC_CHANNEL_0;c.ledc_timer=LEDC_TIMER_0;
  c.pin_pwdn=-1;c.pin_reset=-1;c.pin_xclk=10;
  c.pin_sccb_sda=40;c.pin_sccb_scl=39;
  c.pin_d0=15;c.pin_d1=17;c.pin_d2=18;c.pin_d3=16;
  c.pin_d4=14;c.pin_d5=12;c.pin_d6=11;c.pin_d7=48;
  c.pin_vsync=38;c.pin_href=47;c.pin_pclk=13;
  c.xclk_freq_hz=20000000;c.pixel_format=PIXFORMAT_JPEG;
  c.frame_size=FRAMESIZE_QSXGA;c.jpeg_quality=10;
  c.fb_count=2;c.fb_location=CAMERA_FB_IN_PSRAM;c.grab_mode=CAMERA_GRAB_LATEST;
  esp_err_t err=esp_camera_init(&c);
  if(err!=ESP_OK){Serial.printf("EPSERR camera_init_0x%x\n",(unsigned)err);return;}
  sensor_t* s=esp_camera_sensor_get();
  if(s){
    sensorPID=s->id.PID;
    currentSize=s->status.framesize;
    if(!sizeMode(captureSize,snapshotQuality)){Serial.println("EPSERR initial_resolution_failed");return;}
    // Seeed examples apply vertical flip for OV3660. Keep orientation fixed once calibrated.
    if(s->id.PID==OV3660_PID) s->set_vflip(s,1);
  }
  // Warm up auto exposure/white balance. Keep captures unpowered for first experiments.
  for(int i=0;i<3;i++){camera_fb_t* f=esp_camera_fb_get();if(f)esp_camera_fb_return(f);delay(150);}
  ready=true;Serial.println("EPSREADY 1");
}
void loop() {
  while(Serial.available()){
    int v=Serial.read();
    if(v=='\r')continue;
    if(v=='\n'){
      if(!overflow && used){command[used]=0;runCommand(command);}
      else if(overflow) Serial.println("EPSERR command_too_long");
      used=0;overflow=false;
    }else if(!overflow){
      if(used<sizeof(command)-1)command[used++]=(char)v;else overflow=true;
    }
  }
  delay(2);
}
