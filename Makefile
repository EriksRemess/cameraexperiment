PREFIX ?= $(HOME)/.local
DESTDIR ?=
CARGO ?= cargo
INSTALL ?= install

APP_NAME := cameraexperiment
APP_ID := lv.apps.CameraExperiment
BINARY := target/release/$(APP_NAME)
DATA_DIR := $(DESTDIR)$(PREFIX)/share/$(APP_NAME)
BIN_DIR := $(DESTDIR)$(PREFIX)/bin
APP_DIR := $(DESTDIR)$(PREFIX)/share/applications
ICON_DIR := $(DESTDIR)$(PREFIX)/share/icons/hicolor/256x256/apps
ICON_PATH := $(ICON_DIR)/$(APP_NAME).png
DESKTOP_FILE := $(APP_ID).desktop

.PHONY: all build install uninstall

all: build

build:
	$(CARGO) build --release

cameraexperiment.png: cameraexperiment.svg
	magick -background none cameraexperiment.svg -resize 256x256 cameraexperiment.png

$(DESKTOP_FILE): cameraexperiment.desktop.in
	sed \
		-e 's|@BINDIR@|$(PREFIX)/bin|g' \
		-e 's|@ICON_PATH@|$(PREFIX)/share/icons/hicolor/256x256/apps/$(APP_NAME).png|g' \
		cameraexperiment.desktop.in > $(DESKTOP_FILE)

install: build cameraexperiment.png $(DESKTOP_FILE)
	$(INSTALL) -Dm755 $(BINARY) $(BIN_DIR)/$(APP_NAME)
	$(INSTALL) -Dm644 $(DESKTOP_FILE) $(APP_DIR)/$(APP_ID).desktop
	$(INSTALL) -Dm644 cameraexperiment.png $(ICON_DIR)/$(APP_NAME).png
	$(INSTALL) -Dm644 models/rvm_mobilenetv3_fp32.onnx $(DATA_DIR)/models/rvm_mobilenetv3_fp32.onnx

uninstall:
	rm -f $(BIN_DIR)/$(APP_NAME)
	rm -f $(APP_DIR)/$(APP_ID).desktop
	rm -f $(ICON_DIR)/$(APP_NAME).png
	rm -f $(DESKTOP_FILE)
	rm -rf $(DATA_DIR)
