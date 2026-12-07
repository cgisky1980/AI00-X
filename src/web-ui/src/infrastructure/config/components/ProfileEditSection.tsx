/**
 * ProfileEditSection — 会员资料编辑表单（昵称/签名/联系方式）。
 *
 * 2026-12-03 从「设置·账户」搬到「我的账号 · 账号资料」：改为两列紧凑网格，
 * 不再一项一行；形象编辑器已拆到「个人形象」独立页，这里不包含头像。
 */
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button, Input, Select } from '@/component-library';
import {
  updateMemberProfile,
  type MemberProfileV1Response,
  type ProfileUpdateFields,
} from '@/infrastructure/account/api';
import './ProfileEditSection.scss';

export interface ProfileEditSectionProps {
  profile: MemberProfileV1Response;
  /** Non-avatar profile details; avatar data itself never uses this shape. */
  details?: {
    phone?: string | null;
    location?: string | null;
    website?: string | null;
    birthdate?: string | null;
    gender?: string | null;
    preferred_language?: string | null;
  };
  onUpdated: () => void | Promise<void>;
}

type SaveStatus = 'idle' | 'saving' | 'saved' | 'error';

export const ProfileEditSection: React.FC<ProfileEditSectionProps> = ({
  profile,
  details,
  onUpdated,
}) => {
  const { t } = useTranslation('settings/account');
  const original = {
    nickname: profile.nickname ?? '',
    bio: profile.bio ?? '',
    phone: details?.phone ?? '',
    location: details?.location ?? profile.location ?? '',
    website: details?.website ?? profile.website ?? '',
    birthdate: details?.birthdate ?? '',
    gender: details?.gender ?? '',
    preferredLanguage: details?.preferred_language ?? '',
  };
  const [nickname, setNickname] = useState(original.nickname);
  const [bio, setBio] = useState(original.bio);
  const [phone, setPhone] = useState(original.phone);
  const [location, setLocation] = useState(original.location);
  const [website, setWebsite] = useState(original.website);
  const [birthdate, setBirthdate] = useState(original.birthdate);
  const [gender, setGender] = useState(original.gender);
  const [preferredLanguage, setPreferredLanguage] = useState(original.preferredLanguage);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>('idle');
  const [errorMsg, setErrorMsg] = useState('');
  const [urlError, setUrlError] = useState('');

  const hasChanges = !urlError && (
    nickname !== original.nickname || bio !== original.bio || phone !== original.phone ||
    location !== original.location || website !== original.website || birthdate !== original.birthdate ||
    gender !== original.gender || preferredLanguage !== original.preferredLanguage
  );

  const validateUrl = (value: string): boolean => !value || /^https?:\/\/.+/i.test(value);

  const handleSave = async () => {
    if (!hasChanges || urlError) return;
    const fields: ProfileUpdateFields = {};
    if (nickname !== original.nickname) fields.nickname = nickname.trim();
    if (bio !== original.bio) fields.bio = bio.trim();
    if (phone !== original.phone) fields.phone = phone.trim();
    if (location !== original.location) fields.location = location.trim();
    if (website !== original.website) fields.website = website.trim();
    if (birthdate !== original.birthdate) fields.birthdate = birthdate;
    if (gender !== original.gender) fields.gender = gender;
    if (preferredLanguage !== original.preferredLanguage) fields.preferred_language = preferredLanguage;
    setSaveStatus('saving');
    setErrorMsg('');
    try {
      await updateMemberProfile(fields);
      setSaveStatus('saved');
      await onUpdated();
    } catch (reason) {
      setSaveStatus('error');
      setErrorMsg(reason instanceof Error ? reason.message : String(reason));
    }
  };

  const handleReset = () => {
    setNickname(original.nickname);
    setBio(original.bio);
    setPhone(original.phone);
    setLocation(original.location);
    setWebsite(original.website);
    setBirthdate(original.birthdate);
    setGender(original.gender);
    setPreferredLanguage(original.preferredLanguage);
    setUrlError('');
    setSaveStatus('idle');
    setErrorMsg('');
  };

  const genderOptions = [
    { value: '', label: t('profileEdit.genderPreferNotToSay', { defaultValue: '不愿透露' }) },
    { value: 'male', label: t('profileEdit.genderMale', { defaultValue: '男' }) },
    { value: 'female', label: t('profileEdit.genderFemale', { defaultValue: '女' }) },
    { value: 'other', label: t('profileEdit.genderOther', { defaultValue: '其他' }) },
  ];
  const languageOptions = [
    { value: 'zh-CN', label: '简体中文' },
    { value: 'en-US', label: 'English' },
  ];

  return (
    <div className="ai00-x-profile-edit-section">
      <div className="ai00-x-profile-edit-grid">
        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.nickname', { defaultValue: '昵称' })}
          </span>
          <Input
            value={nickname}
            onChange={(event) => setNickname(event.target.value)}
            placeholder={t('profileEdit.nickname', { defaultValue: '昵称' })}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.phone', { defaultValue: '手机' })}
          </span>
          <Input
            value={phone}
            onChange={(event) => setPhone(event.target.value)}
            placeholder={t('profileEdit.phone', { defaultValue: '手机' })}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.location', { defaultValue: '位置' })}
          </span>
          <Input
            value={location}
            onChange={(event) => setLocation(event.target.value)}
            placeholder={t('profileEdit.location', { defaultValue: '位置' })}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.website', { defaultValue: '网站' })}
          </span>
          <Input
            value={website}
            onChange={(event) => {
              const value = event.target.value;
              setWebsite(value);
              setUrlError(
                validateUrl(value)
                  ? ''
                  : t('profileEdit.invalidUrl', {
                      defaultValue: '网址需以 http:// 或 https:// 开头',
                    }),
              );
            }}
            placeholder="https://"
            error={Boolean(urlError)}
            errorMessage={urlError || undefined}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.birthdate', { defaultValue: '生日' })}
          </span>
          <Input
            type="date"
            value={birthdate}
            onChange={(event) => setBirthdate(event.target.value)}
            max={new Date().toISOString().split('T')[0]}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.gender', { defaultValue: '性别' })}
          </span>
          <Select
            value={gender}
            onChange={(value) => setGender(String(value))}
            options={genderOptions}
          />
        </label>

        <label className="ai00-x-profile-field">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.preferredLanguage', { defaultValue: '偏好语言' })}
          </span>
          <Select
            value={preferredLanguage}
            onChange={(value) => setPreferredLanguage(String(value))}
            options={languageOptions}
          />
        </label>

        <label className="ai00-x-profile-field ai00-x-profile-field--full">
          <span className="ai00-x-profile-field__label">
            {t('profileEdit.bio', { defaultValue: '个人简介' })}
          </span>
          <textarea
            className="ai00-x-profile-field__textarea"
            value={bio}
            onChange={(event) => setBio(event.target.value)}
            placeholder={t('profileEdit.bio', { defaultValue: '个人简介' })}
            rows={3}
          />
        </label>
      </div>

      <div className="ai00-x-profile-edit-actions">
        {saveStatus === 'saved' && (
          <span className="ai00-x-profile-edit-status is-success">
            {t('profileEdit.saved', { defaultValue: '已保存' })}
          </span>
        )}
        {saveStatus === 'error' && (
          <span className="ai00-x-profile-edit-status is-error">
            {t('profileEdit.saveFailed', { defaultValue: '保存失败' })}
            {errorMsg ? `: ${errorMsg}` : ''}
          </span>
        )}
        <Button
          variant="secondary"
          size="small"
          onClick={handleReset}
          disabled={!hasChanges || saveStatus === 'saving'}
        >
          {t('profileEdit.reset', { defaultValue: '重置' })}
        </Button>
        <Button
          variant="primary"
          size="small"
          onClick={() => void handleSave()}
          disabled={!hasChanges || Boolean(urlError) || saveStatus === 'saving'}
        >
          {saveStatus === 'saving'
            ? t('profileEdit.saving', { defaultValue: '保存中…' })
            : t('profileEdit.save', { defaultValue: '保存' })}
        </Button>
      </div>
    </div>
  );
};

export default ProfileEditSection;
