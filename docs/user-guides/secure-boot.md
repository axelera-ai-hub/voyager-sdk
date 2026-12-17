---
title: "Secure Boot"
---
# Secure Boot

With UEFI Secure Boot on, the kernel only loads modules signed with a key it
trusts. DKMS signs `axelera_aipu` with a key it creates on this machine, so that
key has to be enrolled once as a Machine Owner Key (MOK). Until it is, the module
does not load, `modprobe` fails with `Key was rejected by service`, and the card
looks missing.

The key is per machine because DKMS builds the driver on each machine, and a
module can only be signed where its private key is. Enrolling needs someone at
the console because shim, the first-stage bootloader, asks to confirm the key
before the OS starts.

On a development machine you can turn Secure Boot off in the BIOS instead.

Check the state at any time:

```bash
/usr/share/axelera-driver-dkms/scripts/secureboot.sh status
```

The `secureboot.sh` script comes with driver 1.8.6 and later.

---

## 1. Queue the key for enrollment

**If the machine has no DKMS signing key yet**, the driver install creates one
and asks for a one-time password (8 to 16 characters). This dialog comes from
Ubuntu, not from the driver package:

![Configuring Secure Boot notice](../images/secure-boot/install-notice.png)

![Configuring Secure Boot password prompt](../images/secure-boot/install-password.png)

The install then ends with:

![Install warning: the key is queued for enrollment](../images/secure-boot/install-warning.png)

**Otherwise**, the warning says the key is not enrolled. This happens if the
machine already had a key or the install ran unattended. Queue the key yourself:

```bash
sudo /usr/share/axelera-driver-dkms/scripts/secureboot.sh enroll
```

This creates the key if there is none, prints the certificate it queues, and
asks for a one-time password.

---

## 2. Enroll the key in MOK Manager

Reboot at the machine's console, or over a remote KVM session, since this step
runs before the OS starts. MOK Manager only takes the arrow keys and Enter.

1. Press a key within 10 seconds. Otherwise the machine boots without enrolling
   the key, and you have to queue it again.

   ![Press any key to perform MOK management](../images/secure-boot/mok-countdown.png)

2. Choose **Enroll MOK**.

   ![Perform MOK management menu](../images/secure-boot/mok-menu.png)

3. Choose **Continue**. To check the key first, choose **View key 0**: its
   Subject is the certificate the install or `enroll` queued. Press any key to
   go back.

   ![Enroll MOK: View key 0 and Continue](../images/secure-boot/mok-enroll.png)

   ![View key 0](../images/secure-boot/mok-view-key.png)

4. Choose **Yes**.

   ![Enroll the key(s)? Yes](../images/secure-boot/mok-confirm.png)

5. Enter the password you chose when the key was queued. Nothing is shown as
   you type.

   ![Password prompt](../images/secure-boot/mok-password.png)

6. Choose **Reboot**.

   ![Reboot](../images/secure-boot/mok-reboot.png)

After the reboot, `status` reports that `axelera_aipu` is signed with the
enrolled certificate, and the module loads.

Each machine needs this once. Later kernel updates and driver releases are
signed with the same key, so they keep loading.

---

## See also

- [Install the SDK](sdk-install.md) — installing the driver
- [axdevice](../reference/tools/axdevice.md) — check that the driver is loaded and the device is detected
