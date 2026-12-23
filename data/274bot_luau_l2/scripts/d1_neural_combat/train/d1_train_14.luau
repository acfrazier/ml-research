manifest {
    apiVersion = 2,
    name = "Taverley Black Dragons Neural",
    version = "1.0.0",
    author = "dave",
    description = "Neural PvE Black Dragon killer with corpse check, Dragon bones looting, and dual ripcord escape.",
    category = "Combat",
    tags = { "pve", "dragons", "looting", "neural-combat" },
    settings = {
        max_ticks = { type = "number", default = 260, min = 100, max = 500, label = "Max Ticks" },
        loot_bones = { type = "boolean", default = true, label = "Loot Dragon Bones" },
    },
    capabilities = {},
}

local BLACK_DRAGON_ID = 54
local FALADOR_TELE = 1170

local function lootDragonBones(api: Api)
    if not api.settings.bool("loot_bones", true) or api.inventory.free() == 0 then return end
    for _, item in ipairs(api.ground({ name = "Dragon bones", radius = 8 })) do
        api.interact.obj(item.tile.x, item.tile.z, item.tile.level, "Take", item.id)
        api.wait()
        break
    end
end

local function ripcordOut(api: Api)
    if api.inventory.count("Ring of dueling(8)") > 0 then
        api.interact.heldByName("Ring of dueling(8)", "Rub")
        api.wait()
        api.dialog.answer(1)
    else
        api.interface.button(FALADOR_TELE)
        api.wait()
    end
end

return {
    tick = function(api: Api)
        for _, npc in ipairs(api.npcs({ id = BLACK_DRAGON_ID, radius = 15 })) do
            if npc.maxHp > 0 and npc.hp <= 0 then
                api.wait()
                return
            end
        end
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = BLACK_DRAGON_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 260)),
            fleeHpPct = 25,
            emergencyHp = 20,
            lockEquipSwitches = true,
        })
        if res.outcome == "target_npc_dead" then
            api.wait()
            lootDragonBones(api)
            if api.inventory.free() <= 2 and api.bank.openNearest().status == "done" then
                api.bank.deposit("Dragon bones")
                api.bank.close()
            end
        elseif res.outcome == "flee" then
            api.log("Ripcord at Black Dragons:", res.reason)
            ripcordOut(api)
        end
        api.wait()
    end,
}
